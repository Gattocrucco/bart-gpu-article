// OpenCV ml driver, see ../../README.md. One source for every release from
// 1.0.0 to 2.4.x: setup-mac.sh compiles it together with the cxcore/core and
// ml sources of each release, so the binary contains that release only.
//
// usage: bench --impl I --version V --config C --data DIR --work W --threads T
//
// Built with -DTL_GBT for opencv-gbt (CvGBTrees), otherwise opencv-rf
// (CvRTrees). -DTL_OLD_HEADERS for 1.0 and 2.0 (cxcore.h, ml.h), otherwise the
// opencv2/ headers of 2.2 and later. -DTL_TBB when the release is built with
// TBB: the driver then holds a tbb::task_scheduler_init(T) while training, so
// that TBB uses T threads (2.2 and 2.3 have no thread setting for TBB; in 2.4
// cvSetNumThreads does the same).
//
// Reads the raw float64 files of the dataset (column-major X), converts X and
// y to the float32 row-sample CvMat that the ml module takes (inside fit_s:
// it is the dataset container), trains, predicts the test set row by row
// (outside fit_s) and prints the result line of the contract last. The
// version is the CV_VERSION of the headers it was compiled with; "modules" is
// what the library itself reports (cvGetModuleInfo), compiled into it from
// the same headers.

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <time.h>

#ifdef TL_OLD_HEADERS
#include "cxcore.h"
#include "ml.h"
#else
#include "opencv2/core/core_c.h"
#include "opencv2/ml/ml.hpp"
#endif

#ifdef TL_TBB
#include "tbb/task_scheduler_init.h"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

static double now()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void die(const char* msg, const char* arg)
{
    fprintf(stderr, "bench: %s %s\n", msg, arg ? arg : "");
    exit(2);
}

static std::vector<double> read_f64(const std::string& path, size_t count)
{
    std::vector<double> out(count);
    FILE* f = fopen(path.c_str(), "rb");
    if (!f)
        die("cannot open", path.c_str());
    if (fread(&out[0], sizeof(double), count, f) != count)
        die("short read of", path.c_str());
    fclose(f);
    return out;
}

// the depth at which every release stops splitting, whatever max_depth asks
// (CvDTreeTrainData::set_params), and the node size below which the forest
// does not split
static const int DEPTH_CAP = 25;
static const int MIN_SAMPLE_COUNT = 5;

// depth of the deepest leaf and number of leaves of a tree, and how many rows
// (of the bootstrap sample) sit in leaves that only the depth cap kept whole:
// those at the cap with more rows than the minimum
static void tree_shape(const CvDTreeNode* node, int& max_depth, int& leaves,
                       long long& capped_rows)
{
    if (!node->left) {
        leaves++;
        if (node->depth > max_depth)
            max_depth = node->depth;
        if (node->depth >= DEPTH_CAP && node->sample_count > MIN_SAMPLE_COUNT)
            capped_rows += node->sample_count;
        return;
    }
    tree_shape(node->left, max_depth, leaves, capped_rows);
    tree_shape(node->right, max_depth, leaves, capped_rows);
}

#ifdef TL_GBT
// CvGBTrees keeps its trees in a protected member, CvSeq** weak (one
// sequence of CvDTree* per class, a single one in regression)
class TLGBTrees : public CvGBTrees
{
public:
    CvSeq* trees() const { return weak ? weak[0] : 0; }
};
#endif

int main(int argc, char** argv)
{
    std::string data_dir, impl, version, config;
    int work = -1, threads = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string key = argv[i];
        if (key == "--data") data_dir = argv[i + 1];
        else if (key == "--work") work = atoi(argv[i + 1]);
        else if (key == "--threads") threads = atoi(argv[i + 1]);
        else if (key == "--impl") impl = argv[i + 1];
        else if (key == "--version") version = argv[i + 1];
        else if (key == "--config") config = argv[i + 1];
        else die("unknown argument", argv[i]);
    }
    if (data_dir.empty() || work < 1)
        die("need --data and --work", 0);

    int n = 0, p = 0, ntest = 0;
    {
        std::string path = data_dir + "/dims.txt";
        FILE* f = fopen(path.c_str(), "r");
        if (!f || fscanf(f, "%d %d %d", &n, &p, &ntest) != 3)
            die("cannot read", path.c_str());
        fclose(f);
    }
    std::vector<double> X = read_f64(data_dir + "/X.f64", (size_t)n * p);
    std::vector<double> y = read_f64(data_dir + "/y.f64", n);
    std::vector<double> Xtest = read_f64(data_dir + "/Xtest.f64", (size_t)ntest * p);
    std::vector<double> ytest = read_f64(data_dir + "/ytest.f64", ntest);

    // the thread setting of the release: cvSetNumThreads sets the OpenMP
    // threads where the library is built with OpenMP (2.0), and does nothing
    // otherwise; TBB (2.2 and later) through the scheduler object below
    cvSetNumThreads(threads);
#ifdef TL_TBB
    tbb::task_scheduler_init tbb_init(threads);
#endif

    // the version strings compiled into the library's own module records
    const char* modules = "";
    cvGetModuleInfo(0, &modules, 0);

    double t0 = now();
    CvMat* train = cvCreateMat(n, p, CV_32FC1);
    CvMat* resp = cvCreateMat(n, 1, CV_32FC1);
    for (int i = 0; i < n; i++) {
        float* row = train->data.fl + (size_t)i * p;
        for (int j = 0; j < p; j++)
            row[j] = (float)X[(size_t)j * n + i];
        resp->data.fl[i] = (float)y[i];
    }
    // the float64 copy is not needed any more: free it, to lower the peak
    std::vector<double>().swap(X);
    // every variable ordered, the response too: regression
    CvMat* var_type = cvCreateMat(p + 1, 1, CV_8UC1);
    cvSet(var_type, cvScalarAll(CV_VAR_ORDERED));

#ifdef TL_GBT
    // squared loss, W trees, shrinkage 0.1, no subsampling, depth 6, no
    // surrogates; the rest at the defaults of CvGBTreesParams
    CvGBTreesParams params(CvGBTrees::SQUARED_LOSS, work, 0.1f, 1.0f, 6, false);
    TLGBTrees model;
    bool ok = model.train(train, CV_ROW_SAMPLE, resp, 0, 0, var_type, 0, params);
#else
    // regression, W trees, 33 variables tried per split, minimum sample count
    // 5, the largest depth the release allows (set_params caps it), no
    // surrogates, no variable importance, stop on the number of trees only
    CvRTParams params(INT_MAX, MIN_SAMPLE_COUNT, 0.0f, false, 10, 0, false, 33, work, 0.0f,
                      CV_TERMCRIT_ITER);
    CvRTrees model;
    bool ok = model.train(train, CV_ROW_SAMPLE, resp, 0, 0, var_type, 0, params);
#endif
    double fit_s = now() - t0;
    if (!ok)
        die("train returned false", 0);

    std::vector<float> row(p);
    CvMat sample = cvMat(1, p, CV_32FC1, &row[0]);
    double sse = 0;
    for (int i = 0; i < ntest; i++) {
        for (int j = 0; j < p; j++)
            row[j] = (float)Xtest[(size_t)j * ntest + i];
        double err = model.predict(&sample) - ytest[i];
        sse += err * err;
    }
    double rmse = sqrt(sse / ntest);

    // shape of the trees, to check the depth settings
    int max_depth = 0, max_leaves = 0, ntrees = 0;
    long long capped_rows = 0;
#ifdef TL_GBT
    CvSeq* seq = model.trees();
    ntrees = seq ? seq->total : 0;
#else
    ntrees = model.get_tree_count();
#endif
    for (int k = 0; k < ntrees; k++) {
        int depth = 0, leaves = 0;
#ifdef TL_GBT
        const CvDTree* tree = *(CvDTree**)cvGetSeqElem(seq, k);
#else
        const CvDTree* tree = model.get_tree(k);
#endif
        tree_shape(tree->get_root(), depth, leaves, capped_rows);
        if (depth > max_depth) max_depth = depth;
        if (leaves > max_leaves) max_leaves = leaves;
    }

    int omp_threads = 0;
#ifdef _OPENMP
    omp_threads = omp_get_max_threads();
#endif

    fflush(stdout);
    printf("\n{\"fit_s\": %.6f, \"work\": %d, \"version\": \"%s\", \"rmse_test\": %.9g, "
           "\"modules\": \"%s\", \"threads\": %d, \"omp_max_threads\": %d, "
           "\"tbb\": %s, \"trees\": %d, \"tree_max_depth\": %d, \"tree_max_leaves\": %d, "
           "\"capped_rows_fraction\": %.6g}\n",
           fit_s, work, CV_VERSION, rmse, modules, threads, omp_threads,
#ifdef TL_TBB
           "true",
#else
           "false",
#endif
           ntrees, max_depth, max_leaves,
           ntrees ? (double)capped_rows / ((double)ntrees * n) : 0.0);
    fflush(stdout);
    return 0;
}
