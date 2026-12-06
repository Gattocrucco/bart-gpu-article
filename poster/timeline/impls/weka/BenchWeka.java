/*
 * Weka driver, see ../../README.md and releases.json.
 *
 * Impls and configs:
 *
 * - weka/reptree: gradient boosting with squared error,
 *   weka.classifiers.meta.AdditiveRegression with shrinkage 0.1 and W
 *   iterations over weka.classifiers.trees.REPTree, unpruned (pruning would
 *   hold out a fold of the data) and of maximum depth 6.
 * - weka-bagging/forest: weka.classifiers.meta.Bagging of W unpruned REPTrees
 *   of unlimited depth, bags of 100% of the data, minimum leaf weight 5, on
 *   T execution slots where the release has them.
 * - weka-bagging/m5, in 3.2 only, which has no REPTree: weka.classifiers.Bagging
 *   of W regression trees of weka.classifiers.m5.M5Prime (-O r), whose pruning
 *   cannot be turned off.
 * - weka/stump and weka/m5, in 3.2 only, and not in the catalog (see the
 *   README): AdditiveRegression over its default DecisionStump, and over those
 *   M5Prime trees. Neither can be given a depth of 6.
 *
 * Everything else is at the defaults of the release. The option letters
 * changed between releases (see options()); the effective options, as the
 * classifier reports them after parsing, go to stderr.
 *
 * Compiled by `run` against the weka.jar of each environment, because the API
 * changed (weka.core.Instance became an interface in 3.7, Instances.add a
 * boolean), and run on the JDK of the environment. The data are read from the
 * raw float64 files of the dataset (column-major X, see common/tl.py) into
 * Weka Instances; fit_s is the construction of the training Instances plus
 * buildClassifier, the test RMSE comes from classifyInstance.
 *
 * Version: weka.core.Version.VERSION where the jar has it (3.6.0 and 3.8.7
 * here); otherwise (3.2, 3.3.5, 3.4, which carry no version string) the SHA-1 of the
 * loaded weka.jar, looked up in the table below of the jars that setup-mac.sh
 * extracts from the release files of SourceForge, whose MD5 it checks against
 * SourceForge's.
 */

import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.BufferedInputStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.security.MessageDigest;
import java.util.Collection;
import java.util.HashMap;
import java.util.Map;

import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.FastVector;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.OptionHandler;

public class BenchWeka {

  /** SHA-1 of the weka.jar of the releases that have no version string. */
  static final Map<String, String> JAR_SHA1 = new HashMap<String, String>();
  static {
    // weka-3-2/3.2/weka-3-2.jar, MD5 492f1035c4a5164649c42ea9ecd60c2c
    JAR_SHA1.put("77b90ca1ea875695a5c36e231439da8b203105a7", "3.2");
    // weka-3-3/3.3.5/weka-3-3-5.jar, MD5 9d5552d1e58c321e3c2c49b4988dc0f9
    JAR_SHA1.put("922e0e74944f1a9bcd49409679ade13f72353c1e", "3.3.5");
    // weka-3-4/3.4/weka-3-4.jar, MD5 3c1c214644fe429c99d9320499cee045
    JAR_SHA1.put("8c95b6f9f47ceaacafa021b98c86ca263c185d14", "3.4");
  }

  public static void main(String[] argv) throws Exception {
    Map<String, String> args = parseArgs(argv);
    String impl = args.get("impl");
    String requested = args.get("version");
    String config = args.get("config");
    String dataDir = args.get("data");
    int work = Integer.parseInt(args.get("work"));
    int threads = Integer.parseInt(args.get("threads"));

    // the jar must be the one of the environment of this release
    File jar = new File(Instances.class.getProtectionDomain().getCodeSource()
        .getLocation().toURI()).getCanonicalFile();
    String env = new File(System.getProperty("tl.env")).getCanonicalPath();
    if (!jar.getPath().startsWith(env + File.separator)) {
      throw new RuntimeException(jar + " is not from " + env);
    }
    String version = jarVersion(jar);
    System.err.println("weka.jar: " + jar + ", version " + version);

    // the data, column-major X
    String[] dims = readText(new File(dataDir, "dims.txt")).trim().split("\\s+");
    int n = Integer.parseInt(dims[0]);
    int p = Integer.parseInt(dims[1]);
    int ntest = Integer.parseInt(dims[2]);
    double[][] X = readColumns(new File(dataDir, "X.f64"), n, p);
    double[] y = readColumns(new File(dataDir, "y.f64"), n, 1)[0];
    double[][] Xtest = readColumns(new File(dataDir, "Xtest.f64"), ntest, p);
    double[] ytest = readColumns(new File(dataDir, "ytest.f64"), ntest, 1)[0];

    String[] options = options(impl, config, version, work, threads);
    Classifier model = newClassifier(impl);
    ((OptionHandler) model).setOptions(options.clone());
    System.err.println("options: " + join(((OptionHandler) model).getOptions()));

    long start = System.nanoTime();
    Instances train = instances(X, y, n, p);
    X = null;
    model.buildClassifier(train);
    double fitS = (System.nanoTime() - start) / 1e9;

    Instances test = instances(Xtest, ytest, ntest, p);
    double sse = 0;
    for (int i = 0; i < ntest; i++) {
      double err = model.classifyInstance(test.instance(i)) - ytest[i];
      sse += err * err;
    }
    double rmse = Math.sqrt(sse / ntest);

    int trees = treesBuilt(model, impl, version);
    if (trees != work) {
      throw new RuntimeException("built " + trees + " trees instead of " + work);
    }
    Classifier first = firstTree(model);
    String extra = ", \"trees\": " + trees;
    if (first != null && first.getClass().getName().endsWith(".M5Prime")) {
      // its text form is the whole tree, node by node: only count the leaves
      // that the pruning left
      Object leaves = first.getClass().getMethod("measureNumLeaves").invoke(first);
      extra += ", \"first_tree_leaves\": " + ((Double) leaves).longValue();
    } else if (first != null && !first.getClass().getName().endsWith(".DecisionStump")) {
      String text = first.toString();
      extra += ", \"first_tree_depth\": " + depth(text);
      System.err.println("first tree:" + (text.length() > 4000 ? text.substring(0, 4000) + "..." : text));
    }
    Runtime rt = Runtime.getRuntime();
    extra += ", \"heap_max_mb\": " + rt.maxMemory() / 1048576;

    System.out.flush();
    System.out.println();
    System.out.println("{\"fit_s\": " + fitS + ", \"work\": " + work + ", \"version\": \""
        + version + "\", \"rmse_test\": " + rmse + ", \"options\": \"" + join(options).replace("\"", "\\\"")
        + "\"" + extra + "}");
    System.out.flush();
  }

  /** The options of the classifier, by impl, config and release. */
  static String[] options(String impl, String config, String version, int work, int threads) {
    boolean v32 = version.equals("3.2");
    boolean v333 = version.startsWith("3.3.");
    boolean v34 = version.startsWith("3.4");
    // the regression tree of 3.2: M5' with a constant at the leaves instead
    // of a linear model
    String m5 = "weka.classifiers.m5.M5Prime";
    String[] m5Opts = {"-O", "r"};
    // REPTree: -P no pruning; the maximum depth is -D up to 3.4, -L after
    String depthFlag = (v333 || v34) ? "-D" : "-L";
    if (impl.equals("weka") && v32) {
      // -B "classifier options", -M maximum number of models
      check(config.equals("stump") || config.equals("m5"), "config of weka 3.2: stump, m5");
      String base = config.equals("stump") ? "weka.classifiers.DecisionStump"
          : m5 + " " + join(m5Opts);
      return new String[] {"-S", "0.1", "-M", "" + work, "-B", base};
    } else if (impl.equals("weka")) {
      check(config.equals("reptree"), "config of weka: reptree");
      String base = "weka.classifiers.trees.REPTree";
      String[] baseOpts = {"-P", depthFlag, "6"};
      if (v333) {
        // -B "classifier options", -M maximum number of models
        return new String[] {"-S", "0.1", "-M", "" + work, "-B", base + " " + join(baseOpts)};
      } else if (v34) {
        // -W "classifier options", -M maximum number of models
        return new String[] {"-S", "0.1", "-M", "" + work, "-W", base + " " + join(baseOpts)};
      } else {
        // IteratedSingleClassifierEnhancer: -I iterations, -W classifier -- options
        return concat(new String[] {"-S", "0.1", "-I", "" + work, "-W", base, "--"}, baseOpts);
      }
    } else if (impl.equals("weka-bagging") && v32) {
      check(config.equals("m5"), "config of weka-bagging 3.2: m5");
      return concat(new String[] {"-P", "100", "-I", "" + work, "-W", m5, "--"}, m5Opts);
    } else if (impl.equals("weka-bagging")) {
      check(config.equals("forest"), "config of weka-bagging: forest");
      // fully grown: no depth limit, no pruning; minimum leaf weight 5
      String base = "weka.classifiers.trees.REPTree";
      String[] baseOpts = {"-P", "-M", "5"};
      String[] opts = {"-P", "100", "-I", "" + work, "-W", base};
      if (hasClass("weka.classifiers.ParallelIteratedSingleClassifierEnhancer")) {
        opts = concat(opts, new String[] {"-num-slots", "" + threads});
      }
      return concat(concat(opts, new String[] {"--"}), baseOpts);
    }
    throw new IllegalArgumentException("unknown impl " + impl);
  }

  static Classifier newClassifier(String impl) throws Exception {
    String name = impl.equals("weka") ? "AdditiveRegression" : "Bagging";
    // up to 3.2 the meta-classifiers are in weka.classifiers itself
    String pkg = hasClass("weka.classifiers.meta." + name) ? "weka.classifiers.meta."
        : "weka.classifiers.";
    return (Classifier) Class.forName(pkg + name).newInstance();
  }

  /** Training or test Instances: p numeric attributes and a numeric class. */
  static Instances instances(double[][] X, double[] y, int n, int p) throws Exception {
    FastVector atts = new FastVector(p + 1);
    for (int j = 0; j < p; j++) {
      atts.addElement(new Attribute("x" + j));
    }
    atts.addElement(new Attribute("y"));
    Instances data = new Instances("tl", atts, n);
    data.setClassIndex(p);
    // weka.core.Instance is a class up to 3.6, an interface implemented by
    // DenseInstance from 3.7 on
    Class<?> cls = hasClass("weka.core.DenseInstance") ? Class.forName("weka.core.DenseInstance")
        : Class.forName("weka.core.Instance");
    Constructor<?> make = cls.getConstructor(double.class, double[].class);
    for (int i = 0; i < n; i++) {
      double[] values = new double[p + 1];
      for (int j = 0; j < p; j++) {
        values[j] = X[j][i];
      }
      values[p] = y[i];
      data.add((Instance) make.newInstance(1.0, values));
    }
    return data;
  }

  /** The number of trees the ensemble built, from its private fields. */
  static int treesBuilt(Classifier model, String impl, String version) throws Exception {
    if (impl.equals("weka")) {
      Object models = field(model, "m_additiveModels");
      if (models != null) {
        int size = ((FastVector) models).size();
        // ZeroR first; up to 3.3.5 it then drops the last tree it built
        return version.startsWith("3.3.") || version.equals("3.2") ? size : size - 1;
      }
      Object its = field(model, "m_NumIterationsPerformed");
      if (its == null) {
        its = field(model, "m_numItsPerformed");
      }
      if (its != null) {
        return (Integer) its;
      }
    }
    Object classifiers = field(model, "m_Classifiers");
    if (classifiers instanceof Object[]) {
      int count = 0;
      for (Object c : (Object[]) classifiers) {
        if (c != null) {
          count++;
        }
      }
      return count;
    }
    if (classifiers instanceof Collection) {
      return ((Collection<?>) classifiers).size();
    }
    throw new RuntimeException("cannot count the trees of " + model.getClass());
  }

  static Classifier firstTree(Classifier model) throws Exception {
    Object models = field(model, "m_additiveModels");
    if (models != null) {
      return (Classifier) ((FastVector) models).elementAt(1);
    }
    Object classifiers = field(model, "m_Classifiers");
    if (classifiers instanceof Object[]) {
      return (Classifier) ((Object[]) classifiers)[0];
    }
    if (classifiers instanceof java.util.List) {
      return (Classifier) ((java.util.List<?>) classifiers).get(0);
    }
    return null;
  }

  /** Levels of splits of a REPTree, from the indentation of its text form. */
  static int depth(String text) {
    int max = 0;
    for (String line : text.split("\n")) {
      if (line.indexOf(" : ") < 0) {
        continue;
      }
      int level = 1;
      int at = 0;
      while (line.startsWith("|   ", at)) {
        level++;
        at += 4;
      }
      max = Math.max(max, level);
    }
    return max;
  }

  static Object field(Object obj, String name) throws Exception {
    for (Class<?> c = obj.getClass(); c != null; c = c.getSuperclass()) {
      try {
        Field f = c.getDeclaredField(name);
        f.setAccessible(true);
        return f.get(obj);
      } catch (NoSuchFieldException e) {
        // look in the superclass
      }
    }
    return null;
  }

  static String jarVersion(File jar) throws Exception {
    String sha1 = sha1(jar);
    System.err.println("weka.jar SHA-1: " + sha1);
    if (hasClass("weka.core.Version")) {
      return (String) Class.forName("weka.core.Version").getField("VERSION").get(null);
    }
    String version = JAR_SHA1.get(sha1);
    if (version == null) {
      throw new RuntimeException("unknown weka.jar without a version: " + sha1);
    }
    return version;
  }

  static boolean hasClass(String name) {
    try {
      Class.forName(name);
      return true;
    } catch (ClassNotFoundException e) {
      return false;
    }
  }

  static void check(boolean ok, String message) {
    if (!ok) {
      throw new IllegalArgumentException(message);
    }
  }

  static String[] concat(String[] a, String[] b) {
    String[] out = new String[a.length + b.length];
    System.arraycopy(a, 0, out, 0, a.length);
    System.arraycopy(b, 0, out, a.length, b.length);
    return out;
  }

  static String join(String[] parts) {
    StringBuilder sb = new StringBuilder();
    for (String s : parts) {
      if (s == null || s.length() == 0) {
        continue;
      }
      if (sb.length() > 0) {
        sb.append(' ');
      }
      sb.append(s.indexOf(' ') >= 0 ? "\"" + s + "\"" : s);
    }
    return sb.toString();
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
