# Driver for Breiman's Fortran 77 regression forest RFR.f (13 Mar 2002), see
# ../../README.md. One config: `default`.
#
# RFR.f takes the data dimensions and the forest settings as compile-time
# parameters and reads a hard-coded example file, so each run generates a
# source from the pristine RFR.f, compiles it and runs it:
# - the PARAMETER statement gets our dimensions and `jbt = W` trees, with
#   Breiman's own mtry = mdim/3 = 33 and nthsize = 5 (nodes with at most 5
#   cases are not split), no importance, no per-tree printing. `imax0`, which
#   gfortran lacks, becomes the standard `max`.
# - the block that reads his `boshouse` example is replaced by a call to
#   `tlread`, appended to the source, which reads our binary files (the
#   program's arrays are single precision, as in the original).
# - `tlclock` calls around the tree loop time it; `tlsave` writes the
#   test-set predictions `ypred` that the program already maintains, after
#   zeroing them before the loop (see below).
# The tree-growing code, the bootstrap, the per-tree out-of-bag and test-set
# predictions and the random number generator are untouched. The program is
# compiled with -std=f2003, otherwise gfortran's GNU intrinsic RAND shadows
# the program's own `rand` function.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
dims <- scan(file.path(args$data, "dims.txt"), quiet = TRUE)
n <- dims[1]; p <- dims[2]; ntest <- dims[3]

src_path <- file.path(Sys.getenv("TL_ENV"), "RFR.f")
src <- readLines(src_path)
version <- if (grepl("13 Mar 2002", src[1])) "RFR-2002" else src[1]

# replace lines `from`..`to` (the first match of each pattern) with `new`
replace_block <- function(src, from, to, new) {
    i <- grep(from, src)[1]
    j <- i - 1 + grep(to, src[i:length(src)])[1]
    if (is.na(i) || is.na(j)) stop("pattern not found in RFR.f: ", from)
    c(src[seq_len(i - 1)], new, src[-seq_len(j)])
}

src <- replace_block(src, "^\\s*parameter\\(mdim=", "impprint=0\\)", c(
    sprintf("      parameter(mdim=%d,nsample=%d,ntest=%d,nthsize=5,", p, n, ntest),
    sprintf("     1  nrnodes=2*(nsample/nthsize)+1,jprint=0,jbt=%d,mtry=mdim/3,", args$work),
    "     1  imp=0,nimp=max(imp*nsample,1),mimp=max(imp*mdim,1),",
    "     1  th=.5,impprint=0)"
))
# RFR.f never initializes the running mean of the test predictions `ypred`
# (Fortran 77 compilers kept main-program arrays in zeroed static storage;
# gfortran puts this small one on the stack). Garbage that happens to be finite
# drops out at the first tree (0 * garbage), NaN does not: on macOS it made a
# few predictions NaN. So zero it, before the timer starts.
src <- replace_block(src, "file='boshouse'", "close\\(7\\)", c(
    "      call tlread(x,y,xts,yts,mdim,nsample,ntest)",
    "      call zervr(ypred,ntest)",
    "      call tlclock(0)"
))
src <- replace_block(src, "^c\\s*end of tree iterations", "^c\\s*end of tree iterations", c(
    "      call tlclock(1)",
    "      call tlsave(ypred,ntest)",
    "c	end of tree iterations======================================="
))
src <- c(src, "
      subroutine tlread(x,y,xts,yts,mdim,nsample,ntest)
c     read the timeline dataset: raw little-endian float64, X column-major
      real x(mdim,nsample),y(nsample),xts(mdim,ntest),yts(ntest)
      character(len=4096) ddir
      call get_command_argument(1,ddir)
      call tlrd1(trim(ddir)//'/X.f64',trim(ddir)//'/y.f64',
     1  x,y,mdim,nsample)
      call tlrd1(trim(ddir)//'/Xtest.f64',trim(ddir)//'/ytest.f64',
     1  xts,yts,mdim,ntest)
      end

      subroutine tlrd1(fx,fy,x,y,mdim,ns)
      character(len=*) fx,fy
      real x(mdim,ns),y(ns)
      double precision, allocatable :: a(:,:),b(:)
      allocate(a(ns,mdim),b(ns))
      open(7,file=fx,access='stream',form='unformatted',status='old')
      read(7) a
      close(7)
      open(7,file=fy,access='stream',form='unformatted',status='old')
      read(7) b
      close(7)
      do k=1,ns
      y(k)=real(b(k))
      do j=1,mdim
      x(j,k)=real(a(k,j))
      end do
      end do
      deallocate(a,b)
      end

      subroutine tlclock(iflag)
c     wall-clock seconds between the calls with iflag=0 and iflag=1
      integer(kind=8) it0,it1,irate
      save it0
      if(iflag.eq.0) then
      call system_clock(it0,irate)
      else
      call system_clock(it1,irate)
      write(*,'(a,f0.6)') 'TLFIT ',dble(it1-it0)/dble(irate)
      end if
      end

      subroutine tlsave(ypred,ntest)
c     write the test-set predictions as float64
      real ypred(ntest)
      character(len=4096) fout
      call get_command_argument(2,fout)
      open(8,file=trim(fout),access='stream',form='unformatted',
     1  status='replace')
      write(8) (dble(ypred(n)),n=1,ntest)
      close(8)
      end
")

work <- tempfile("rfr")  # inside R's session tempdir, removed when R exits
dir.create(work)
writeLines(src, file.path(work, "rfr.f"))
exe <- file.path(work, "rfr")
# TL_GFORTRAN: set by `run` on macOS, where gfortran is Homebrew's
status <- system2(Sys.getenv("TL_GFORTRAN", "gfortran"),
                  c("-O2", "-std=f2003", "-w", "-o", exe, file.path(work, "rfr.f")))
if (status != 0) stop("gfortran failed")

pred_file <- file.path(work, "ypred.f64")
out <- system2(exe, c(normalizePath(args$data), pred_file), stdout = TRUE)
if (!is.null(attr(out, "status"))) stop("rfr exited with status ", attr(out, "status"))
writeLines(out, stderr())
fit_s <- as.numeric(sub("^\\s*TLFIT\\s+", "", grep("TLFIT", out, value = TRUE)))
pred <- readBin(pred_file, "double", n = ntest, size = 8, endian = "little")
ytest <- readBin(file.path(args$data, "ytest.f64"), "double", n = ntest,
                 size = 8, endian = "little")

tl_report(fit_s, args$work, version, pred, ytest)
