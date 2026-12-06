// TMVA driver, see ../../README.md. One source for every release:
// setup-mac.sh compiles it
// - with -DTL_OLD_TMVA, together with the tmva/ sources of a ROOT 5 release
//   (5.24/00, 5.26/00, 5.28/00) into one binary that links the libraries of the
//   current ROOT from conda-forge, but never its libTMVA (see build.mk);
// - without it, against the current ROOT and its own libTMVA.
//
// usage: bench --impl I --version V --config C --data DIR --work W --threads T
//
// impl tmva-rf: a random forest out of TMVA's BDT (Bagging, randomised trees);
// tmva-gbt: gradient boosting (BoostType=Grad); tmva-bdt: AdaBoost.R2, the
// only boosting for regression of ROOT 5.24. config ncuts20: nCuts at its
// default (20); ncuts255: nCuts=255. W trees (NTrees).
//
// Reads the raw float64 files of the dataset (column-major X). Inside fit_s:
// builds a memory-resident TTree of n + ntest rows (100 Float_t branches and
// the target, TMVA's input), hands it to the Factory (DataLoader in ROOT 6)
// with a block split, all n first rows for training and the ntest last ones
// for testing, books the BDT (which builds TMVA's data set) and trains it:
// the first half of MethodBase::TrainMethod, which calls Train(). The second
// half, left out, predicts the training set and writes the weight files.
// Then predicts the test events (outside fit_s) and prints the result line
// last. TMVA logs to std::cout: that goes to stderr.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <time.h>
#include <unistd.h>
#include <vector>

#include "TFile.h"
#include "TMemFile.h"
#include "TROOT.h"
#include "TTree.h"
#include "TString.h"
#include "TCut.h"
#include "RVersion.h"

#include "TMVA/Factory.h"
#include "TMVA/MethodBase.h"
#include "TMVA/MethodBDT.h"
#include "TMVA/DecisionTree.h"
#include "TMVA/DataSet.h"
#include "TMVA/Event.h"
#include "TMVA/Types.h"
#include "TMVA/Version.h"

#ifdef TL_OLD_TMVA
// TL_SOURCE_VERSION: the content of build/version_number of the source tree
#include "tl_source.h"
#include "TMVA/Config.h"
#include "TSystem.h"
#else
#include "TMVA/DataLoader.h"
#include "TMVA/Config.h"
#include "ROOT/TThreadExecutor.hxx"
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

// "5.24/00" -> "5.24.00"
static std::string dotted(std::string v)
{
    for (size_t i = 0; i < v.size(); i++)
        if (v[i] == '/') v[i] = '.';
    while (!v.empty() && (v[v.size() - 1] == '\n' || v[v.size() - 1] == ' '))
        v.erase(v.size() - 1);
    return v;
}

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

    // TMVA writes its log to std::cout: send it to stderr, and keep stdout
    // (C stdio, which does not go through std::cout) for the result line
    std::cout.rdbuf(std::cerr.rdbuf());

#ifndef TL_OLD_TMVA
    // the thread pool of ROOT's implicit multithreading, which TMVA's
    // executor picks up when TMVA::Config is first used; one thread: serial
    if (threads > 1)
        ROOT::EnableImplicitMT(threads);
#endif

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

    // the BDT options: W trees, regression variance, and per impl
    TString opts = TString::Format("!H:!V:NTrees=%d:SeparationType=RegressionVariance", work);
    if (impl == "tmva-rf") {
        // a random forest: bagging, 33 variables drawn at each node, leaves of
        // at least 5 events, no pruning, no binding limit on depth or nodes
        opts += ":BoostType=Bagging:UseRandomisedTrees=True:UseNvars=33:nEventsMin=5"
                ":PruneMethod=NoPruning:MaxDepth=1000000";
#ifdef TL_OLD_TMVA
        opts += ":NNodesMax=1000000000";
#else
        // ROOT 6 draws a sample of 0.6 n by default: n, as a bootstrap
        opts += ":BaggedSampleFraction=1";
#endif
    } else if (impl == "tmva-gbt") {
        // gradient boosting, depth 6 (at most 64 leaves), shrinkage 0.1, no
        // subsampling
        opts += ":BoostType=Grad:Shrinkage=0.1:MaxDepth=6";
#ifdef TL_OLD_TMVA
        opts += ":UseBaggedGrad=False";  // Huber loss, the only one there is
#else
        // squared error; minimum leaf of 40 events, the default of ROOT 5
        // at these n (the current default, 0.2% of the events, would bind
        // before the depth does)
        opts += ":UseBaggedBoost=False:RegressionLossFunctionBDTG=LeastSquares:nEventsMin=40";
#endif
    } else if (impl == "tmva-bdt") {
        // AdaBoost.R2 (quadratic loss, the default), depth 6, no pruning (the
        // default, automatic pruning, holds out half the events)
        opts += ":BoostType=AdaBoostR2:MaxDepth=6:PruneMethod=NoPruning";
    } else {
        die("unknown impl", impl.c_str());
    }
    if (config == "ncuts255")
        opts += ":nCuts=255";
    else if (config != "ncuts20")
        die("unknown config", config.c_str());

    double t0 = now();

    // the input of TMVA: a memory-resident TTree, training rows then test rows
    gROOT->cd();
    TTree* tree = new TTree("tl", "tl");
    tree->SetDirectory(0);
    std::vector<Float_t> row(p + 1);
    for (int j = 0; j < p; j++)
        tree->Branch(TString::Format("x%d", j), &row[j], TString::Format("x%d/F", j));
    tree->Branch("y", &row[p], "y/F");
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < p; j++)
            row[j] = (Float_t)X[(size_t)j * n + i];
        row[p] = (Float_t)y[i];
        tree->Fill();
    }
    for (int i = 0; i < ntest; i++) {
        for (int j = 0; j < p; j++)
            row[j] = (Float_t)Xtest[(size_t)j * ntest + i];
        row[p] = (Float_t)ytest[i];
        tree->Fill();
    }
    // the float64 copy is not needed any more: free it, to lower the peak
    std::vector<double>().swap(X);

    // the output file of the Factory, in memory: it gets only the monitoring
    // histograms of the training
    TFile* out = new TMemFile("tl_tmva.root", "RECREATE");
#ifdef TL_OLD_TMVA
    // the ROOT 5 MethodBase creates its weight file directory ("weights" in
    // the working directory) when it is constructed: point it to the existing
    // temporary directory. No weight file is written (see below)
    TMVA::gConfig().GetIONames().fWeightFileDir = gSystem->TempDirectory();
#endif
    TString split = TString::Format(
        "nTrain_Regression=%d:nTest_Regression=%d:SplitMode=Block:NormMode=None:!V", n, ntest);
#ifdef TL_OLD_TMVA
    TMVA::Factory* factory =
        new TMVA::Factory("tl", out, "!V:!Silent:Color=False:DrawProgressBar=False");
    TMVA::Factory& loader = *factory;
#else
    TMVA::Factory* factory = new TMVA::Factory(
        "tl", out,
        "!V:!Silent:Color=False:DrawProgressBar=False:AnalysisType=Regression:ModelPersistence=False");
    TMVA::DataLoader* dataloader = new TMVA::DataLoader("tl");
    TMVA::DataLoader& loader = *dataloader;
#endif
    for (int j = 0; j < p; j++)
        loader.AddVariable(TString::Format("x%d", j), 'F');
    loader.AddTarget("y");
    loader.AddRegressionTree(tree, 1.0);
    loader.PrepareTrainingAndTestTree(TCut(""), split);
#ifdef TL_OLD_TMVA
    TMVA::MethodBase* method = factory->BookMethod(TMVA::Types::kBDT, "BDT", opts);
#else
    TMVA::MethodBase* method = factory->BookMethod(dataloader, TMVA::Types::kBDT, "BDT", opts);
#endif
    TMVA::MethodBDT* bdt = dynamic_cast<TMVA::MethodBDT*>(method);
    if (!bdt)
        die("BookMethod did not return a MethodBDT", 0);
#ifdef TL_OLD_TMVA
    // what Factory::TrainAllMethods("Regression") does before TrainMethod (in
    // 5.24 the Factory has no analysis type, and the methods are booked as
    // classifiers; 5.26 already set it in BookMethod, from AddTarget)
    method->SetAnalysisType(TMVA::Types::kRegression);
#endif
    if ((int)method->Data()->GetNTrainingEvents() != n || (int)method->Data()->GetNTestEvents() != ntest)
        die("TMVA did not take n training and ntest test events", 0);

    // the first half of MethodBase::TrainMethod
    double t1 = now();
    method->Data()->SetCurrentType(TMVA::Types::kTraining);
#ifndef TL_OLD_TMVA
    TMVA::Event::SetIsTraining(kTRUE);
#endif
    method->BaseDir()->cd();
    method->GetTransformationHandler().CalcTransformations(method->Data()->GetEventCollection());
    method->Train();
    double t2 = now();
    double fit_s = t2 - t0;

    // predict the test events (the last ntest of the tree, in order)
#ifndef TL_OLD_TMVA
    TMVA::Event::SetIsTraining(kFALSE);
#endif
    method->Data()->SetCurrentType(TMVA::Types::kTesting);
    long nt = method->Data()->GetNEvents();
    if (nt != ntest)
        die("wrong number of test events", 0);
    double sse = 0;
    int target_mismatch = 0;
    for (long i = 0; i < nt; i++) {
        method->Data()->SetCurrentEvent(i);
        if (method->Data()->GetEvent()->GetTarget(0) != (Float_t)ytest[i])
            target_mismatch++;
        double err = method->GetRegressionValues()[0] - ytest[i];
        sse += err * err;
    }
    double rmse = sqrt(sse / ntest);
    if (target_mismatch)
        die("the test events are not the test set in order", 0);

    // shape of the trees, to check the depth and node size settings
    const std::vector<TMVA::DecisionTree*>& forest = bdt->GetForest();
    UInt_t max_depth = 0, max_leaves = 0;
    double leaves_sum = 0;
    for (size_t k = 0; k < forest.size(); k++) {
        UInt_t depth = forest[k]->GetTotalTreeDepth();
        UInt_t leaves = forest[k]->CountLeafNodes();
        if (depth > max_depth) max_depth = depth;
        if (leaves > max_leaves) max_leaves = leaves;
        leaves_sum += leaves;
    }

#ifdef TL_OLD_TMVA
    std::string source_version = dotted(TL_SOURCE_VERSION);
    int pool = 1;
#else
    std::string source_version = dotted(gROOT->GetVersion());
    int pool = TMVA::Config::Instance().GetThreadExecutor().GetPoolSize();
#endif

    fflush(stdout);
    printf("\n{\"fit_s\": %.6f, \"work\": %d, \"version\": \"%s\", \"rmse_test\": %.9g, "
           "\"tmva_release\": \"%s\", \"tmva_training_version\": \"%s\", \"root_libs\": \"%s\", "
           "\"threads\": %d, \"tmva_pool\": %d, \"setup_s\": %.6f, \"train_s\": %.6f, "
           "\"trees\": %d, \"tree_max_depth\": %u, \"tree_max_leaves\": %u, "
           "\"tree_mean_leaves\": %.6g, \"options\": \"%s\"}\n",
           fit_s, work, source_version.c_str(), rmse, TMVA_RELEASE,
           method->GetTrainingTMVAVersionString().Data(), gROOT->GetVersion(), threads, pool,
           t1 - t0, t2 - t1, (int)forest.size(), max_depth, max_leaves,
           forest.empty() ? 0.0 : leaves_sum / forest.size(), opts.Data());
    fflush(stdout);
    fflush(stderr);
    // skip the destructors of ROOT and TMVA at exit
    _exit(0);
}
