/*
 * jforests driver, see ../../README.md and releases.json.
 *
 * Config `hist`: jforests' GradientBoosting of RegressionTrees (squared
 * error: each tree fits the residuals), i.e. its learning.algorithm
 * "GradientBoosting-RegressionTree", with boosting.num-trees W,
 * boosting.learning-rate 0.1, trees.num-leaves 64 (grown best-first; jforests
 * has no depth limit) and params.num-threads T, no validation set, and
 * everything else at the release's defaults (no row or feature sampling;
 * minimum leaf size 0.25% of the training rows; leaf outputs capped at 100).
 *
 * jforests trains on pre-binned features. Its own pipeline (generate-bin:
 * FeatureAnalyzer, DiscreteSparseTextFileGenerator, BinaryFileGenerator)
 * rescales each feature linearly from [min, max] to the integers 0..32766
 * (logarithmically if max - min >= 32766), and makes one bin per distinct
 * integer: up to 32767 bins, with no option to change that. The driver
 * reproduces that pipeline in memory from the raw float64 files, with the
 * minimum and maximum of the training set (the test set is rescaled with
 * them), instead of going through SVMlight text files. fit_s is that
 * binning plus the training.
 *
 * 0.0.1 and 0.3 throw a NullPointerException without a validation set (in
 * GradientBoosting.preprocess, the only place that does not check for it):
 * the driver subclasses GradientBoosting to add the check that upstream added
 * in 2014 (commit 0a32f85, in 0.5). The release jars are unmodified.
 *
 * Version: the jars carry none that tells the releases apart (their
 * pom.properties says 0.0.1-SNAPSHOT for both 0.0.1 and 0.3), so it is the
 * SHA-1 of the loaded jar, looked up in the table below: the SHA-1s that the
 * Google Code archive lists for its downloads, and that of the jar of release
 * 0.5 in the git repository.
 */

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Properties;

import edu.uci.jforests.dataset.BitNumericArray;
import edu.uci.jforests.dataset.ByteNumericArray;
import edu.uci.jforests.dataset.Dataset;
import edu.uci.jforests.dataset.Feature;
import edu.uci.jforests.dataset.NumericArray;
import edu.uci.jforests.dataset.ShortNumericArray;
import edu.uci.jforests.eval.RMSE;
import edu.uci.jforests.learning.LearningUtils;
import edu.uci.jforests.learning.boosting.GradientBoosting;
import edu.uci.jforests.learning.trees.Ensemble;
import edu.uci.jforests.learning.trees.regression.RegressionTreeLearner;
import edu.uci.jforests.sample.Sample;
import edu.uci.jforests.util.ConfigHolder;
import edu.uci.jforests.util.Constants;
import edu.uci.jforests.util.concurrency.BlockingThreadPoolExecutor;

public class BenchJforests {

  static final Map<String, String> JAR_SHA1 = new HashMap<String, String>();
  static {
    // code.google.com/archive/p/jforests/downloads
    JAR_SHA1.put("c5bd071d7028cfe0ca486a765a053808b0f76ce7", "0.0.1");
    JAR_SHA1.put("0e8441d9413c8c8d0d765d8b9478db57623b8528", "0.3");
    // github.com/yasserg/jforests releases/jforests-0.5.jar
    JAR_SHA1.put("4a77b176e659f6571103dfab6058609675b6de3e", "0.5");
  }

  /** The largest rescaled feature value of FeatureAnalyzer. */
  static final int MAX_FEATURE_VALUE = Short.MAX_VALUE - 1;

  /** GradientBoosting that accepts no validation set, as it does from 0.5 on. */
  static class Boosting extends GradientBoosting {
    @Override
    protected void preprocess() {
      Arrays.fill(trainPredictions, 0, curTrainSet.size, 0);
      if (curValidSet != null) {
        Arrays.fill(validPredictions, 0, curValidSet.size, 0);
      }
    }
  }

  public static void main(String[] argv) throws Exception {
    Map<String, String> args = parseArgs(argv);
    String config = args.get("config");
    String dataDir = args.get("data");
    int work = Integer.parseInt(args.get("work"));
    int threads = Integer.parseInt(args.get("threads"));
    check(config.equals("hist"), "jforests has only the config hist");

    File jar = new File(GradientBoosting.class.getProtectionDomain().getCodeSource()
        .getLocation().toURI()).getCanonicalFile();
    String env = new File(System.getProperty("tl.env")).getCanonicalPath();
    check(jar.getPath().startsWith(env + File.separator), jar + " is not from " + env);
    String sha1 = sha1(jar);
    String version = JAR_SHA1.get(sha1);
    check(version != null, "unknown jforests jar " + jar + ", SHA-1 " + sha1);
    System.err.println("jforests jar: " + jar + ", SHA-1 " + sha1 + ", version " + version);

    String[] dims = readText(new File(dataDir, "dims.txt")).trim().split("\\s+");
    int n = Integer.parseInt(dims[0]);
    int p = Integer.parseInt(dims[1]);
    int ntest = Integer.parseInt(dims[2]);
    double[][] X = readColumns(new File(dataDir, "X.f64"), n, p);
    double[] y = readColumns(new File(dataDir, "y.f64"), n, 1)[0];
    double[][] Xtest = readColumns(new File(dataDir, "Xtest.f64"), ntest, p);
    double[] ytest = readColumns(new File(dataDir, "ytest.f64"), ntest, 1)[0];

    Properties props = new Properties();
    props.setProperty("boosting.num-trees", "" + work);
    props.setProperty("boosting.learning-rate", "0.1");
    props.setProperty("trees.num-leaves", "64");
    props.setProperty("params.num-threads", "" + threads);
    System.err.println("properties: " + props);

    long start = System.nanoTime();
    // FeatureAnalyzer's statistics, of the training set
    double[] min = new double[p];
    double[] factor = new double[p];
    boolean[] onLogScale = new boolean[p];
    for (int f = 0; f < p; f++) {
      double lo = Double.POSITIVE_INFINITY;
      double hi = Double.NEGATIVE_INFINITY;
      for (int i = 0; i < n; i++) {
        lo = Math.min(lo, X[f][i]);
        hi = Math.max(hi, X[f][i]);
      }
      min[f] = lo;
      double range = hi - lo;
      if (range < MAX_FEATURE_VALUE) {
        factor[f] = MAX_FEATURE_VALUE / range;
      } else {
        factor[f] = MAX_FEATURE_VALUE / Math.log(range + 1);
        onLogScale[f] = true;
      }
    }
    Dataset train = dataset(X, y, n, p, min, factor, onLogScale, true);
    X = null;

    // as ClassificationApp.run does, with no validation set
    ConfigHolder configHolder = new ConfigHolder(props);
    Constants.init(n);
    Sample trainSet = new Sample(train).getRandomSubSample(1.0, new java.util.Random(1));
    BlockingThreadPoolExecutor.init(threads);
    Boosting learner = new Boosting();
    learner.init(configHolder, n, n, new RMSE());
    RegressionTreeLearner treeLearner = new RegressionTreeLearner();
    treeLearner.init(train, configHolder, n);
    learner.setSubModule(treeLearner);
    Ensemble ensemble = learner.learn(trainSet, null);
    double fitS = (System.nanoTime() - start) / 1e9;
    check(ensemble.getNumTrees() == work, "built " + ensemble.getNumTrees() + " trees instead of " + work);

    Dataset test = dataset(Xtest, ytest, ntest, p, min, factor, onLogScale, false);
    double[] pred = new double[ntest];
    LearningUtils.updateScores(new Sample(test), pred, ensemble);
    double sse = 0;
    for (int i = 0; i < ntest; i++) {
      sse += (pred[i] - ytest[i]) * (pred[i] - ytest[i]);
    }
    double rmse = Math.sqrt(sse / ntest);

    int maxLeaves = 0;
    int maxBins = 0;
    for (int t = 0; t < ensemble.getNumTrees(); t++) {
      maxLeaves = Math.max(maxLeaves, ensemble.getTreeAt(t).numLeaves);
    }
    for (Feature f : train.features) {
      maxBins = Math.max(maxBins, f.getNumberOfValues());
    }
    BlockingThreadPoolExecutor.getInstance().shutdownNow();

    System.out.flush();
    System.out.println();
    System.out.println("{\"fit_s\": " + fitS + ", \"work\": " + work + ", \"version\": \"" + version
        + "\", \"rmse_test\": " + rmse + ", \"max_leaves\": " + maxLeaves + ", \"max_bins\": "
        + maxBins + ", \"heap_max_mb\": " + Runtime.getRuntime().maxMemory() / 1048576 + "}");
    System.out.flush();
    System.exit(0);
  }

  /**
   * A Dataset binned as jforests' generate-bin does: DiscreteSparseTextFileGenerator
   * rounds the rescaled values to integers, BinaryFileGenerator makes one bin
   * per distinct integer (0 always among them) and stores the bin indices in
   * the narrowest NumericArray that fits.
   */
  static Dataset dataset(double[][] X, double[] y, int n, int p, double[] min, double[] factor,
      boolean[] onLogScale, boolean train) throws Exception {
    Feature[] features = new Feature[p];
    int[] scaled = new int[n];
    for (int f = 0; f < p; f++) {
      for (int i = 0; i < n; i++) {
        double value = onLogScale[f] ? Math.log(X[f][i] - min[f] + 1) * factor[f]
            : (X[f][i] - min[f]) * factor[f];
        scaled[i] = (int) Math.round(value);
      }
      int[] sorted = scaled.clone();
      Arrays.sort(sorted);
      int[] distinct = new int[n + 1];
      int count = 0;
      boolean zero = false;
      for (int i = 0; i < n; i++) {
        if (count == 0 || sorted[i] != distinct[count - 1]) {
          distinct[count++] = sorted[i];
        }
        zero |= sorted[i] == 0;
      }
      if (!zero) {
        distinct[count++] = 0;
      }
      int[] upperBounds = Arrays.copyOf(distinct, count);
      Arrays.sort(upperBounds);
      NumericArray bins;
      if (count <= 2) {
        bins = new BitNumericArray(n);
      } else if (count <= Byte.MAX_VALUE) {
        bins = new ByteNumericArray(n);
      } else if (count <= Short.MAX_VALUE) {
        bins = new ShortNumericArray(n);
      } else {
        throw new Exception("feature " + f + " has more than " + Short.MAX_VALUE + " values");
      }
      for (int i = 0; i < n; i++) {
        bins.set(i, Arrays.binarySearch(upperBounds, scaled[i]));
      }
      Feature feature = newFeature(bins);
      feature.upperBounds = upperBounds;
      feature.setMin(min[f]);
      feature.setMax(train ? max(X[f]) : min[f]);
      feature.setFactor(factor[f]);
      feature.setOnLogScale(onLogScale[f]);
      features[f] = feature;
    }
    Dataset dataset = new Dataset();
    dataset.init(features, y);
    return dataset;
  }

  /** new Feature(bins) from 0.5 on, new Feature() and the public field bins before. */
  static Feature newFeature(NumericArray bins) throws Exception {
    try {
      Constructor<Feature> make = Feature.class.getConstructor(NumericArray.class);
      return make.newInstance(bins);
    } catch (NoSuchMethodException e) {
      Feature feature = Feature.class.newInstance();
      Field field = Feature.class.getField("bins");
      field.set(feature, bins);
      return feature;
    }
  }

  static double max(double[] a) {
    double out = Double.NEGATIVE_INFINITY;
    for (double v : a) {
      out = Math.max(out, v);
    }
    return out;
  }

  static void check(boolean ok, String message) {
    if (!ok) {
      throw new IllegalArgumentException(message);
    }
  }

  static Map<String, String> parseArgs(String[] argv) {
    Map<String, String> out = new HashMap<String, String>();
    for (int i = 0; i + 1 < argv.length; i += 2) {
      check(argv[i].startsWith("--"), "bad argument " + argv[i]);
      out.put(argv[i].substring(2), argv[i + 1]);
    }
    for (String key : new String[] {"impl", "version", "config", "data", "work", "threads"}) {
      check(out.containsKey(key), "missing --" + key);
    }
    return out;
  }

  /** A raw little-endian float64 file of a column-major (n, p) array, by column. */
  static double[][] readColumns(File file, int n, int p) throws IOException {
    check(file.length() == 8L * n * p, file + " has the wrong size");
    double[][] out = new double[p][n];
    FileChannel ch = new FileInputStream(file).getChannel();
    try {
      ByteBuffer buf = ByteBuffer.allocateDirect(8 * n).order(ByteOrder.LITTLE_ENDIAN);
      for (int j = 0; j < p; j++) {
        buf.clear();
        while (buf.hasRemaining()) {
          if (ch.read(buf) < 0) {
            throw new IOException("short read of " + file);
          }
        }
        buf.flip();
        buf.asDoubleBuffer().get(out[j]);
      }
    } finally {
      ch.close();
    }
    return out;
  }

  static String readText(File file) throws IOException {
    byte[] bytes = new byte[(int) file.length()];
    DataInputStream in = new DataInputStream(new FileInputStream(file));
    try {
      in.readFully(bytes);
    } finally {
      in.close();
    }
    return new String(bytes, "UTF-8");
  }

  static String sha1(File file) throws Exception {
    MessageDigest md = MessageDigest.getInstance("SHA-1");
    InputStream in = new BufferedInputStream(new FileInputStream(file));
    try {
      byte[] buf = new byte[1 << 16];
      int k;
      while ((k = in.read(buf)) > 0) {
        md.update(buf, 0, k);
      }
    } finally {
      in.close();
    }
    StringBuilder sb = new StringBuilder();
    for (byte b : md.digest()) {
      sb.append(String.format("%02x", b));
    }
    return sb.toString();
  }
}
