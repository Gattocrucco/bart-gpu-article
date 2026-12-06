// Force-included first (-include) into every file compiled with the tmva/
// sources of a ROOT 5 release against the current ROOT (setup-mac.sh).
//
// 1. Every ROOT header that those sources and the driver include, so that
//    ROOT's own classes are all declared here, with ROOT's own ClassDef.
//    setup-mac.sh checks, from the dependency files of the build, that no
//    other header of the current ROOT is read later, and that none of its
//    TMVA/ headers is read at all.
// 2. `using namespace std;`, which ROOT 5 gave the code that includes its
//    Riostream.h (and `using std::ostream;` and friends from Riosfwd.h, which
//    its TObject.h and TString.h included): the old sources rely on it.
// 3. ClassDef and ClassImp of the TMVA classes, from here on, empty: no
//    dictionary is generated, so nothing of TMVA is ever declared to ROOT's
//    type system or to cling (whose module of the current TMVA could
//    otherwise be loaded). ClassDef only adds the reflection and I/O
//    functions (Class, IsA, Streamer, ShowMembers...), which training does
//    not call: TMVA keeps its events and trees as plain C++ objects. The
//    histograms and monitoring tree that the training fills are ROOT's own
//    classes, with ROOT's dictionaries.
#include "RConfigure.h"
#include "RVersion.h"
#include "Riostream.h"
#include "Rstrstream.h"
#include "Rtypes.h"
#include "TAxis.h"
#include "TCanvas.h"
#include "TClass.h"
#include "TColor.h"
#include "TCut.h"
#include "TDecompSVD.h"
#include "TDirectory.h"
#include "TEventList.h"
#include "TF1.h"
#include "TFile.h"
#include "TFitter.h"
#include "TFormula.h"
#include "TGraph.h"
#include "TH1.h"
#include "TH1D.h"
#include "TH1F.h"
#include "TH2.h"
#include "TH2D.h"
#include "TH2F.h"
#include "TKey.h"
#include "TLeaf.h"
#include "TList.h"
#include "TMath.h"
#include "TMathBase.h"
#include "TMatrix.h"
#include "TMatrixD.h"
#include "TMatrixDBase.h"
#include "TMatrixDfwd.h"
#include "TMatrixDSym.h"
#include "TMatrixDSymEigen.h"
#include "TMatrixDSymfwd.h"
#include "TMatrixF.h"
#include "TMatrixFfwd.h"
#include "TMemFile.h"
#include "TMethodCall.h"
#include "TMinuit.h"
#include "TMultiLayerPerceptron.h"
#include "TObjArray.h"
#include "TObject.h"
#include "TObjString.h"
#include "TPaletteAxis.h"
#include "TPrincipal.h"
#include "TProfile.h"
#include "TQObject.h"
#include "TRandom3.h"
#include "TRef.h"
#include "TRefArray.h"
#include "TROOT.h"
#include "TSpline.h"
#include "TStopwatch.h"
#include "TString.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TText.h"
#include "TTree.h"
#include "TTreeFormula.h"
#include "TVector.h"
#include "TVectorD.h"
#include "TVectorDfwd.h"
#include "TVectorF.h"
#include "TVectorT.h"
#include "TXMLEngine.h"
#include "TXMLFile.h"

using namespace std;

#undef ClassDef
#define ClassDef(name, id)
#undef ClassImp
#define ClassImp(name)
