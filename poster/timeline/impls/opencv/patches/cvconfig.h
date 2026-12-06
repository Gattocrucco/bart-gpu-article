/* cvconfig.h for the OpenCV 2.x releases built by setup-mac.sh, in place of
   the one their CMake generates. Empty on purpose: the build compiles core and
   ml only, without IPP, CUDA, OpenGL, Eigen or image I/O, and on arm64 without
   SSE. The one switch that matters to ml, HAVE_TBB, is given on the compiler
   command line by setup-mac.sh for the builds with TBB. */
