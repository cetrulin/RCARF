/*
 *    RecurringConceptsAdaptiveRandomForest.java
 *
 *    @author Heitor Murilo Gomes (heitor_murilo_gomes at yahoo dot com dot br)
 *    @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 *
 *    Licensed under the Apache License, Version 2.0 (the "License");
 *    you may not use this file except in compliance with the License.
 *    You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS,
 *    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *    See the License for the specific language governing permissions and
 *    limitations under the License.
 */
package moa.classifiers.meta;

import com.github.javacliparser.FlagOption;
import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import com.github.javacliparser.MultiChoiceOption;
import com.github.javacliparser.StringOption;
import com.yahoo.labs.samoa.instances.Instance;
import java.io.IOException;
import java.io.PrintWriter;
import java.io.Serializable;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.MultiClassClassifier;
import moa.classifiers.core.driftdetection.ChangeDetector;
import moa.classifiers.trees.ARFHoeffdingTree;
import moa.core.DoubleVector;
import moa.core.InstanceExample;
import moa.core.Measurement;
import moa.core.MiscUtils;
import moa.evaluation.BasicClassificationPerformanceEvaluator;
import moa.evaluation.DynamicWindowClassificationPerformanceEvaluator;
import moa.options.ClassOption;

/**
 * Early {@link ARFHoeffdingTree}-specific variant of Recurring Concepts
 * Adaptive Random Forest ({@link RCARF}).
 *
 * <p>Extends Adaptive Random Forest (Gomes et al., Machine Learning, 2017) with
 * a shared per-ensemble Concept History of pre-warning trees evaluated over
 * dynamically resized comparison windows during drift warnings, and optional
 * LUFO capacity bounding.</p>
 *
 * @author Heitor Murilo Gomes (heitor_murilo_gomes at yahoo dot com dot br)
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 * @version $Revision: 1 $
 */
public class RecurringConceptsAdaptiveRandomForest extends AbstractClassifier implements MultiClassClassifier {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "Recurring Concepts Adaptive Random Forest algorithm for evolving data streams from Suarez-Cetrulo et al.";
    }

    public ClassOption treeLearnerOption = new ClassOption(
            "treeLearner",
            'l',
            "Random Forest Tree.",
            ARFHoeffdingTree.class,
            "ARFHoeffdingTree -e 2000000 -g 50 -c 0.01");

    public IntOption ensembleSizeOption = new IntOption(
            "ensembleSize", 's', "The number of trees.", 10, 1, Integer.MAX_VALUE);

    public MultiChoiceOption mFeaturesModeOption = new MultiChoiceOption(
            "mFeaturesMode",
            'o',
            "Defines how m, defined by mFeaturesPerTreeSize, is interpreted. M represents the total number of features.",
            new String[] {
                "Specified m (integer value)",
                "sqrt(M)+1",
                "M-(sqrt(M)+1)",
                "Percentage (M * (m / 100))"
            },
            new String[] {"SpecifiedM", "SqrtM1", "MSqrtM1", "Percentage"},
            1);

    public IntOption mFeaturesPerTreeSizeOption = new IntOption(
            "mFeaturesPerTreeSize",
            'm',
            "Number of features allowed considered for each split. Negative values corresponds to M - m.",
            2,
            Integer.MIN_VALUE,
            Integer.MAX_VALUE);

    public FloatOption lambdaOption = new FloatOption(
            "lambda", 'a', "The lambda parameter for bagging.", 6.0, 1.0, Float.MAX_VALUE);

    public IntOption numberOfJobsOption = new IntOption(
            "numberOfJobs",
            'j',
            "Total number of concurrent jobs (-1 = available processors, 0 or 1 = single-threaded for bit-exact reproducibility).",
            1,
            -1,
            Integer.MAX_VALUE);

    public ClassOption driftDetectionMethodOption = new ClassOption(
            "driftDetectionMethod",
            'x',
            "Change detector for drifts and its parameters.",
            ChangeDetector.class,
            "ADWINChangeDetector -a 1.0E-5");

    public ClassOption warningDetectionMethodOption = new ClassOption(
            "warningDetectionMethod",
            'p',
            "Change detector for warnings (start training bkg learner).",
            ChangeDetector.class,
            "ADWINChangeDetector -a 1.0E-4");

    public FlagOption disableWeightedVote = new FlagOption(
            "disableWeightedVote", 'w', "Disable accuracy-weighted ensemble voting.");

    public FlagOption disableDriftDetectionOption = new FlagOption(
            "disableDriftDetection",
            'u',
            "Disable drift detection (also disables background learners).");

    public FlagOption disableBackgroundLearnerOption = new FlagOption(
            "disableBackgroundLearner",
            'q',
            "Disable background learners and reset active trees immediately on drift.");

    /**
     * Disables Concept History storage and retrieval. Shadows {@code AbstractClassifier.randomSeedOption}
     * ({@code -r}) on the MOA CLI; set the classifier seed programmatically via {@code setRandomSeed(int)}.
     */
    public FlagOption disableRecurringDriftDetectionOption = new FlagOption(
            "disableRecurringDriftDetection",
            'r',
            "Disable storing and retrieving historic learners from Concept History.");

    public FlagOption rememberConceptWindowOption = new FlagOption(
            "rememberConceptWindow",
            'i',
            "Inherit the active comparison window size when retrieving a recurring concept.");

    public IntOption defaultWindowOption = new IntOption(
            "defaultWindow", 'd', "Default size of dynamic comparison windows.", 10, 1, Integer.MAX_VALUE);

    public IntOption windowIncrementsOption = new IntOption(
            "windowIncrements",
            'c',
            "Step size for growing or shrinking dynamic comparison windows.",
            1,
            1,
            Integer.MAX_VALUE);

    public IntOption minWindowSizeOption = new IntOption(
            "minWindowSize", 'z', "Minimum size of dynamic comparison windows.", 5, 1, Integer.MAX_VALUE);

    public IntOption windowResizePolicyOption = new IntOption(
            "windowResizePolicy",
            'y',
            "Policy used to resize dynamic comparison windows (0, 1, or 2).",
            0,
            0,
            2);

    public FloatOption thresholdOption = new FloatOption(
            "thresholdOption",
            't',
            "Decision threshold for dynamic window shrinking (-1 disables threshold shrinking).",
            0.65,
            -1.0,
            Float.MAX_VALUE);

    public FlagOption resizeAllWindowsOption = new FlagOption(
            "resizeAllWindows",
            'b',
            "Allow dynamic resizing on comparison windows of historic Concept History learners.");

    public StringOption eventsLogFileOption = new StringOption(
            "eventsLogFile",
            'e',
            "Destination file path for warning and drift event logs (empty disables file output).",
            "");

    public FlagOption disableEventsLogFileOption = new FlagOption(
            "disableEventsLogFile", 'g', "Disable exporting warning and drift event logs.");

    public IntOption maxConceptHistorySizeOption = new IntOption(
            "maxConceptHistorySize",
            'n',
            "Maximum concepts stored in Concept History with LUFO eviction (0 = unlimited; set > 0 on long streams to bound warning cost).",
            0,
            0,
            Integer.MAX_VALUE);

    protected static final int FEATURES_M = 0;
    protected static final int FEATURES_SQRT = 1;
    protected static final int FEATURES_SQRT_INV = 2;
    protected static final int FEATURES_PERCENT = 3;

    protected static final int SINGLE_THREAD = 0;

    protected RCARFBaseLearner[] ensemble;
    protected long instancesSeen;
    protected int subspaceSize;
    protected BasicClassificationPerformanceEvaluator evaluator;

    private transient ExecutorService executor;
    private transient int activeExecutorJobs;
    protected ConceptHistory conceptHistory;
    protected transient PrintWriter eventsLogFile;

    @Override
    public void resetLearningImpl() {
        closeResources();
        this.ensemble = null;
        this.subspaceSize = 0;
        this.instancesSeen = 0;
        this.evaluator = new BasicClassificationPerformanceEvaluator();
        this.conceptHistory = null;

        initExecutorIfNeeded();
    }

    private void initExecutorIfNeeded() {
        int numberOfJobs = (this.numberOfJobsOption.getValue() == -1)
                ? Runtime.getRuntime().availableProcessors()
                : this.numberOfJobsOption.getValue();
        if (numberOfJobs <= 1) {
            if (this.executor != null) {
                this.executor.shutdownNow();
                this.executor = null;
                this.activeExecutorJobs = 0;
            }
            return;
        }
        if (this.executor == null || this.activeExecutorJobs != numberOfJobs) {
            if (this.executor != null) {
                this.executor.shutdownNow();
            }
            ThreadPoolExecutor pool = new ThreadPoolExecutor(
                    numberOfJobs,
                    numberOfJobs,
                    5L,
                    TimeUnit.SECONDS,
                    new LinkedBlockingQueue<Runnable>(),
                    r -> {
                        Thread t = Executors.defaultThreadFactory().newThread(r);
                        t.setDaemon(true);
                        return t;
                    });
            pool.allowCoreThreadTimeOut(true);
            this.executor = pool;
            this.activeExecutorJobs = numberOfJobs;
        }
    }

    private synchronized ChangeDetector copyPreparedDetector(ClassOption option) {
        return ((ChangeDetector) getPreparedClassOption(option)).copy();
    }

    public void closeResources() {
        if (this.executor != null) {
            this.executor.shutdownNow();
            this.executor = null;
        }
        this.activeExecutorJobs = 0;
        if (this.eventsLogFile != null) {
            this.eventsLogFile.flush();
            this.eventsLogFile.close();
            this.eventsLogFile = null;
        }
    }

    @Override
    public void trainOnInstanceImpl(Instance instance) {
        ++this.instancesSeen;
        if (this.ensemble == null) {
            initEnsemble(instance);
        }
        initExecutorIfNeeded();

        // 1. Evaluate historical Concept History models only while at least one tree has an open warning window.
        if (!this.disableRecurringDriftDetectionOption.isSet()
                && this.conceptHistory != null
                && this.conceptHistory.historyList != null
                && this.conceptHistory.modelsOnWarning.containsValue(true)
                && !this.conceptHistory.historyList.isEmpty()) {
            for (Concept oldModel : this.conceptHistory.historyList.values()) {
                DoubleVector oldModelVote = new DoubleVector(oldModel.ConceptLearner.getVotesForInstance(instance));
                if (oldModel.ConceptLearner.internalWindowEvaluator != null
                        && oldModel.ConceptLearner.internalWindowEvaluator.getAmountOfApplicableModels() > 0) {
                    oldModel.ConceptLearner.internalWindowEvaluator.addResult(
                            new InstanceExample(instance), oldModelVote.getArrayRef());
                }
            }
        }

        Collection<TrainingRunnable> trainers = new ArrayList<TrainingRunnable>();
        for (int i = 0; i < this.ensemble.length; i++) {
            DoubleVector vote = new DoubleVector(this.ensemble[i].getVotesForInstance(instance));
            InstanceExample example = new InstanceExample(instance);
            // 2. Evaluate the active tree on the incoming instance.
            this.ensemble[i].evaluator.addResult(example, vote.getArrayRef());

            // 3. While a warning window is open on slot i, evaluate its background tree for drift comparison.
            if (!this.disableRecurringDriftDetectionOption.isSet()
                    && this.ensemble[i].bkgLearner != null
                    && this.ensemble[i].bkgLearner.internalWindowEvaluator != null
                    && this.ensemble[i].bkgLearner.internalWindowEvaluator.containsIndex(
                            this.ensemble[i].bkgLearner.indexOriginal)) {
                DoubleVector bkgVote = new DoubleVector(this.ensemble[i].bkgLearner.getVotesForInstance(instance));
                this.ensemble[i].bkgLearner.internalWindowEvaluator.addResult(example, bkgVote.getArrayRef());
            }

            // Online Poisson resampling weight (Oza and Russell, 2001).
            int k = MiscUtils.poisson(this.lambdaOption.getValue(), this.classifierRandom);
            if (k > 0) {
                if (this.executor != null) {
                    trainers.add(new TrainingRunnable(this.ensemble[i], instance, k, this.instancesSeen));
                } else {
                    this.ensemble[i].trainOnInstance(instance, k, this.instancesSeen);
                }
            }
        }

        if (this.executor != null && !trainers.isEmpty()) {
            try {
                this.executor.invokeAll(trainers);
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted while training RCARF ensemble threads.", ex);
            }
        }
    }

    @Override
    public double[] getVotesForInstance(Instance instance) {
        Instance testInstance = instance.copy();
        if (this.ensemble == null) {
            initEnsemble(testInstance);
        }
        DoubleVector combinedVote = new DoubleVector();

        for (int i = 0; i < this.ensemble.length; ++i) {
            DoubleVector vote = new DoubleVector(this.ensemble[i].getVotesForInstance(testInstance));
            if (vote.sumOfValues() > 0.0) {
                vote.normalize();
                double acc = this.ensemble[i].evaluator.getPerformanceMeasurements()[1].getValue();
                if (!this.disableWeightedVote.isSet() && acc > 0.0) {
                    for (int v = 0; v < vote.numValues(); ++v) {
                        vote.setValue(v, vote.getValue(v) * acc);
                    }
                }
                combinedVote.addValues(vote);
            }
        }
        return combinedVote.getArrayRef();
    }

    @Override
    public boolean isRandomizable() {
        return true;
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        int treeCount = this.ensemble != null ? this.ensemble.length : this.ensembleSizeOption.getValue();
        int historyCount = (this.conceptHistory != null && this.conceptHistory.historyList != null)
                ? this.conceptHistory.historyList.size()
                : 0;
        out.append("RecurringConceptsAdaptiveRandomForest (trees=")
                .append(treeCount)
                .append(", conceptHistory=")
                .append(historyCount)
                .append(')');
    }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        int warnings = 0;
        int drifts = 0;
        if (this.ensemble != null) {
            for (RCARFBaseLearner member : this.ensemble) {
                if (member != null) {
                    warnings += member.numberOfWarningsDetected;
                    drifts += member.numberOfDriftsDetected;
                }
            }
        }
        int historyCount = (this.conceptHistory != null && this.conceptHistory.historyList != null)
                ? this.conceptHistory.historyList.size()
                : 0;
        return new Measurement[] {
            new Measurement("ensemble size", this.ensemble != null ? this.ensemble.length : 0),
            new Measurement("concept history size", historyCount),
            new Measurement("warnings detected", warnings),
            new Measurement("drifts detected", drifts)
        };
    }

    protected synchronized void logEventLine(String line) {
        if (this.eventsLogFile != null) {
            this.eventsLogFile.println(line);
        }
    }

    protected void initEnsemble(Instance instance) {
        int ensembleSize = this.ensembleSizeOption.getValue();
        this.ensemble = new RCARFBaseLearner[ensembleSize];

        BasicClassificationPerformanceEvaluator classificationEvaluator =
                new BasicClassificationPerformanceEvaluator();
        this.subspaceSize = this.mFeaturesPerTreeSizeOption.getValue();

        // Only instantiate Concept History when explicit recurring-concept handling is enabled.
        if (!this.disableRecurringDriftDetectionOption.isSet()) {
            this.conceptHistory = new ConceptHistory(this.maxConceptHistorySizeOption.getValue());
        }

        String logPath = this.eventsLogFileOption.getValue();
        if (!this.disableEventsLogFileOption.isSet() && logPath != null && !logPath.trim().isEmpty()) {
            try {
                this.eventsLogFile = new PrintWriter(
                        Files.newBufferedWriter(Paths.get(logPath.trim()), StandardCharsets.UTF_8), true);
                this.eventsLogFile.println(
                        "#instance;model;event;last-error;#models;#active_warnings;models_on_warning;"
                                + "applicable_concepts_from_here;recurring_drift_to_history_id");
            } catch (IOException e) {
                System.err.println("Warning: could not open eventsLogFile '" + logPath + "': " + e.getMessage());
                this.eventsLogFile = null;
            }
        } else {
            this.eventsLogFile = null;
        }

        // Compute feature subspace size m from mFeaturesModeOption and mFeaturesPerTreeSizeOption (negative % means 100% - |m|).
        int n = instance.numAttributes() - 1;
        switch (this.mFeaturesModeOption.getChosenIndex()) {
            case FEATURES_SQRT:
                this.subspaceSize = (int) Math.round(Math.sqrt(n)) + 1;
                break;
            case FEATURES_SQRT_INV:
                this.subspaceSize = n - (int) Math.round(Math.sqrt(n) + 1);
                break;
            case FEATURES_PERCENT:
                double percent = this.subspaceSize < 0
                        ? (100 + this.subspaceSize) / 100.0
                        : this.subspaceSize / 100.0;
                this.subspaceSize = (int) Math.round(n * percent);
                break;
            default:
                break;
        }

        // Resolve negative relative subspace sizes (n - |m|) and clamp m to [1, n].
        if (this.subspaceSize < 0) {
            this.subspaceSize = n + this.subspaceSize;
        }
        if (this.subspaceSize <= 0) {
            this.subspaceSize = 1;
        }
        if (this.subspaceSize > n) {
            this.subspaceSize = n;
        }

        ARFHoeffdingTree treeLearner = (ARFHoeffdingTree) getPreparedClassOption(this.treeLearnerOption);
        treeLearner.resetLearning();

        for (int i = 0; i < ensembleSize; ++i) {
            treeLearner.subspaceSizeOption.setValue(this.subspaceSize);
            this.ensemble[i] = new RCARFBaseLearner(
                    i,
                    (ARFHoeffdingTree) treeLearner.copy(),
                    (BasicClassificationPerformanceEvaluator) classificationEvaluator.copy(),
                    this.instancesSeen,
                    !this.disableBackgroundLearnerOption.isSet(),
                    !this.disableDriftDetectionOption.isSet(),
                    this.driftDetectionMethodOption,
                    this.warningDetectionMethodOption,
                    false,
                    !this.disableRecurringDriftDetectionOption.isSet(),
                    false,
                    new Window(
                            this.defaultWindowOption.getValue(),
                            this.windowIncrementsOption.getValue(),
                            this.minWindowSizeOption.getValue(),
                            this.thresholdOption.getValue(),
                            this.rememberConceptWindowOption.isSet(),
                            this.resizeAllWindowsOption.isSet(),
                            this.windowResizePolicyOption.getValue()),
                    null);
        }
    }

    /**
     * Single ensemble slot managing an active {@link ARFHoeffdingTree}, its
     * drift/warning detectors, an optional background tree, and Concept History transitions.
     */
    protected final class RCARFBaseLearner implements Serializable {

        private static final long serialVersionUID = 1L;

        public int indexOriginal;
        public long createdOn;
        public long lastDriftOn;
        public long lastWarningOn;
        public ARFHoeffdingTree classifier;
        public boolean isBackgroundLearner;
        public boolean isOldLearner;

        protected ClassOption driftOption;
        protected ClassOption warningOption;

        protected ChangeDetector driftDetectionMethod;
        protected ChangeDetector warningDetectionMethod;

        public boolean useBkgLearner;
        public boolean useDriftDetector;
        public boolean useRecurringLearner;

        protected RCARFBaseLearner bkgLearner;
        protected Concept tmpCopyOfModel;
        public BasicClassificationPerformanceEvaluator evaluator;
        protected int numberOfDriftsDetected;
        protected int numberOfWarningsDetected;
        protected int timesUsed;

        public DynamicWindowClassificationPerformanceEvaluator internalWindowEvaluator;
        protected double lastError;
        protected Window windowProperties;

        private void init(
                int indexOriginal,
                ARFHoeffdingTree instantiatedClassifier,
                BasicClassificationPerformanceEvaluator evaluatorInstantiated,
                long instancesSeen,
                boolean useBkgLearner,
                boolean useDriftDetector,
                ClassOption driftOption,
                ClassOption warningOption,
                boolean isBackgroundLearner,
                boolean useRecurringLearner,
                boolean isOldLearner,
                Window windowProperties,
                DynamicWindowClassificationPerformanceEvaluator internalEvaluator) {
            this.indexOriginal = indexOriginal;
            this.createdOn = instancesSeen;
            this.lastDriftOn = 0;
            this.lastWarningOn = 0;

            this.classifier = instantiatedClassifier;
            this.evaluator = evaluatorInstantiated;
            this.useBkgLearner = useBkgLearner;
            this.useRecurringLearner = useRecurringLearner;
            this.useDriftDetector = useDriftDetector;

            this.numberOfDriftsDetected = 0;
            this.numberOfWarningsDetected = 0;
            this.isBackgroundLearner = isBackgroundLearner;
            this.timesUsed = 0;

            if (this.useDriftDetector) {
                this.driftOption = driftOption;
                this.driftDetectionMethod = copyPreparedDetector(this.driftOption);
            }
            if (this.useBkgLearner) {
                this.warningOption = warningOption;
                this.warningDetectionMethod = copyPreparedDetector(this.warningOption);
            }
            if (useRecurringLearner) {
                this.windowProperties = windowProperties;
                this.isOldLearner = isOldLearner;
                this.internalWindowEvaluator = internalEvaluator;
            }
        }

        public RCARFBaseLearner(
                int indexOriginal,
                ARFHoeffdingTree instantiatedClassifier,
                BasicClassificationPerformanceEvaluator evaluatorInstantiated,
                long instancesSeen,
                boolean useBkgLearner,
                boolean useDriftDetector,
                ClassOption driftOption,
                ClassOption warningOption,
                boolean isBackgroundLearner,
                boolean useRecurringLearner,
                boolean isOldLearner,
                Window windowProperties,
                DynamicWindowClassificationPerformanceEvaluator bkgInternalEvaluator) {
            init(
                    indexOriginal,
                    instantiatedClassifier,
                    evaluatorInstantiated,
                    instancesSeen,
                    useBkgLearner,
                    useDriftDetector,
                    driftOption,
                    warningOption,
                    isBackgroundLearner,
                    useRecurringLearner,
                    isOldLearner,
                    windowProperties,
                    bkgInternalEvaluator);
        }

        public void reset() {
            // Transition to the winning background or retrieved Concept History tree when available.
            if (this.useBkgLearner && this.bkgLearner != null) {
                if (this.useRecurringLearner && conceptHistory != null) {
                    synchronized (conceptHistory) {
                        // Close this slot's warning window in CH evaluators and archive the pre-warning snapshot.
                        conceptHistory.modelsOnWarning.put(this.indexOriginal, false);
                        if (conceptHistory.historyList != null && !conceptHistory.historyList.isEmpty()) {
                            for (Concept oldModel : conceptHistory.historyList.values()) {
                                if (oldModel.ConceptLearner.internalWindowEvaluator != null
                                        && oldModel.ConceptLearner.internalWindowEvaluator.containsIndex(
                                                this.indexOriginal)) {
                                    oldModel.ConceptLearner.internalWindowEvaluator.deleteModel(this.indexOriginal);
                                }
                            }
                        }
                        if (this.tmpCopyOfModel != null) {
                            this.tmpCopyOfModel.addHistoryID(conceptHistory.nextID());
                            conceptHistory.addConcept(this.tmpCopyOfModel);
                            this.tmpCopyOfModel = null;
                        }
                    }

                    // Inherit the dynamically resized window when -i (rememberConceptWindow) is active.
                    int inheritedSize = this.bkgLearner.windowProperties.windowDefaultSize;
                    if (this.bkgLearner.windowProperties.rememberWindowSize
                            && this.bkgLearner.internalWindowEvaluator != null) {
                        if (this.bkgLearner.internalWindowEvaluator.containsIndex(this.indexOriginal)) {
                            inheritedSize = this.bkgLearner.internalWindowEvaluator.getWindowSize(this.indexOriginal);
                        } else if (this.bkgLearner.internalWindowEvaluator.containsIndex(
                                this.bkgLearner.indexOriginal)) {
                            inheritedSize = this.bkgLearner.internalWindowEvaluator.getWindowSize(
                                    this.bkgLearner.indexOriginal);
                        }
                    }
                    this.bkgLearner.windowProperties.setSize(inheritedSize);
                    this.windowProperties = this.bkgLearner.windowProperties;
                    this.internalWindowEvaluator = null;
                }
                this.classifier = this.bkgLearner.classifier;
                this.driftDetectionMethod = this.bkgLearner.driftDetectionMethod;
                this.warningDetectionMethod = this.bkgLearner.warningDetectionMethod;
                this.evaluator = this.bkgLearner.evaluator;
                this.createdOn = this.bkgLearner.createdOn;
                this.timesUsed = this.bkgLearner.timesUsed;
                this.bkgLearner = null;
            } else {
                this.classifier.resetLearning();
                this.createdOn = instancesSeen;
                this.timesUsed = 0;
                this.driftDetectionMethod = copyPreparedDetector(this.driftOption);
            }
            this.evaluator.reset();
        }

        public void trainOnInstance(Instance instance, double weight, long instancesSeen) {
            Instance weightedInstance = instance.copy();
            weightedInstance.setWeight(instance.weight() * weight);
            this.classifier.trainOnInstance(weightedInstance);
            if (this.bkgLearner != null) {
                this.bkgLearner.classifier.trainOnInstance(instance);
            }

            if (this.useDriftDetector && !this.isBackgroundLearner) {
                boolean correctlyClassifies = this.classifier.correctlyClassifies(instance);
                if (this.useBkgLearner) {
                    this.warningDetectionMethod.input(correctlyClassifies ? 0 : 1);
                    // Repeated warnings after a false alarm replace the pending background learner.
                    if (this.warningDetectionMethod.getChange()) {
                        this.lastWarningOn = instancesSeen;
                        this.numberOfWarningsDetected++;
                        if (this.useRecurringLearner) {
                            saveCurrentConcept();
                        }
                        startWarningWindow();
                    }
                }

                // Check drift detector to compare background and Concept History candidates before replacing the active tree.
                this.driftDetectionMethod.input(correctlyClassifies ? 0 : 1);
                if (this.driftDetectionMethod.getChange()) {
                    this.lastDriftOn = instancesSeen;
                    this.numberOfDriftsDetected++;
                    if (this.useRecurringLearner) {
                        selectNewActiveModel();
                    }
                    this.reset();
                }
            }
            if (eventsLogFile != null && conceptHistory != null) {
                logEventLine(
                        instancesSeen
                                + ";"
                                + this.indexOriginal
                                + ";Train example;"
                                + this.evaluator.getFractionIncorrectlyClassified()
                                + ";"
                                + conceptHistory.modelsOnWarning.size()
                                + ";"
                                + conceptHistory.getNumberOfActiveWarnings()
                                + ";"
                                + conceptHistory.modelsOnWarning
                                + ";N/A;N/A");
            }
        }

        public void saveCurrentConcept() {
            // Snapshot the active tree at warning onset so an uncorrupted pre-drift copy can enter Concept History on drift.
            this.lastError = this.evaluator.getFractionIncorrectlyClassified();
            RCARFBaseLearner tmpConcept = new RCARFBaseLearner(
                    this.indexOriginal,
                    (ARFHoeffdingTree) this.classifier.copy(),
                    (BasicClassificationPerformanceEvaluator) this.evaluator.copy(),
                    this.createdOn,
                    this.useBkgLearner,
                    this.useDriftDetector,
                    this.driftOption,
                    this.warningOption,
                    true,
                    this.useRecurringLearner,
                    true,
                    this.windowProperties.copy(),
                    null);
            tmpConcept.timesUsed = this.timesUsed;

            this.tmpCopyOfModel = new Concept(
                    tmpConcept,
                    this.createdOn,
                    this.evaluator.getPerformanceMeasurements()[0].getValue(),
                    this.lastWarningOn);
            this.tmpCopyOfModel.timesUsed = this.timesUsed;
            this.tmpCopyOfModel.setErrorBeforeWarning(this.lastError);
        }

        public void startWarningWindow() {
            // Attach this slot's warning window to all Concept History models and spawn a fresh background tree.
            this.bkgLearner = null;
            if (this.useRecurringLearner && conceptHistory != null) {
                this.internalWindowEvaluator = null;
                synchronized (conceptHistory) {
                    conceptHistory.modelsOnWarning.put(this.indexOriginal, true);
                    if (conceptHistory.historyList != null && !conceptHistory.historyList.isEmpty()) {
                        for (Concept oldModel : conceptHistory.historyList.values()) {
                            if (oldModel.ConceptLearner.internalWindowEvaluator != null) {
                                oldModel.ConceptLearner.internalWindowEvaluator.addModel(
                                        this.indexOriginal, this.lastError, this.windowProperties.windowSize);
                            } else {
                                DynamicWindowClassificationPerformanceEvaluator tmpInternalWindow =
                                        new DynamicWindowClassificationPerformanceEvaluator(
                                                this.windowProperties.getSize(),
                                                this.windowProperties.getIncrements(),
                                                this.windowProperties.getMinSize(),
                                                this.lastError,
                                                this.windowProperties.getDecisionThreshold(),
                                                this.windowProperties.getDynamicWindowInOldModelsFlag(),
                                                this.windowProperties.getResizingPolicy(),
                                                this.indexOriginal,
                                                "created for old-retrieved classifier in ensembleIndex #"
                                                        + this.indexOriginal);
                                tmpInternalWindow.reset();
                                oldModel.ConceptLearner.internalWindowEvaluator = tmpInternalWindow;
                            }
                        }
                    }
                    if (eventsLogFile != null) {
                        logEventLine(
                                this.lastWarningOn
                                        + ";"
                                        + this.indexOriginal
                                        + ";WARNING-START;"
                                        + this.evaluator.getFractionIncorrectlyClassified()
                                        + ";"
                                        + conceptHistory.modelsOnWarning.size()
                                        + ";"
                                        + conceptHistory.getNumberOfActiveWarnings()
                                        + ";"
                                        + conceptHistory.modelsOnWarning
                                        + ";"
                                        + conceptHistory.historyList.keySet().toString()
                                        + ";N/A");
                    }
                }
            }

            createBkgModel();
            this.warningDetectionMethod = copyPreparedDetector(this.warningOption);
        }

        public void createBkgModel() {
            ARFHoeffdingTree bkgClassifier = (ARFHoeffdingTree) this.classifier.copy();
            bkgClassifier.resetLearning();

            BasicClassificationPerformanceEvaluator bkgEvaluator =
                    (BasicClassificationPerformanceEvaluator) this.evaluator.copy();
            bkgEvaluator.reset();

            DynamicWindowClassificationPerformanceEvaluator bkgInternalWindowEvaluator = null;
            if (this.useRecurringLearner) {
                bkgInternalWindowEvaluator = new DynamicWindowClassificationPerformanceEvaluator(
                        this.windowProperties.getSize(),
                        this.windowProperties.getIncrements(),
                        this.windowProperties.getMinSize(),
                        this.lastError,
                        this.windowProperties.getDecisionThreshold(),
                        true,
                        this.windowProperties.getResizingPolicy(),
                        this.indexOriginal,
                        "created for BKG classifier in ensembleIndex #" + this.indexOriginal);
                bkgInternalWindowEvaluator.reset();
            }

            this.bkgLearner = new RCARFBaseLearner(
                    this.indexOriginal,
                    bkgClassifier,
                    bkgEvaluator,
                    this.lastWarningOn,
                    this.useBkgLearner,
                    this.useDriftDetector,
                    this.driftOption,
                    this.warningOption,
                    true,
                    this.useRecurringLearner,
                    false,
                    this.windowProperties != null ? this.windowProperties.copy() : null,
                    bkgInternalWindowEvaluator);
        }

        public void selectNewActiveModel() {
            // Compare applicable Concept History models against the background tree over the warning window.
            if (conceptHistory == null) {
                return;
            }
            synchronized (conceptHistory) {
                HashMap<Integer, Double> ranking = new HashMap<Integer, Double>();
                for (Concept auxConcept : conceptHistory.historyList.values()) {
                    if (auxConcept.ConceptLearner.internalWindowEvaluator != null
                            && auxConcept.ConceptLearner.internalWindowEvaluator.containsIndex(
                                    this.indexOriginal)) {
                        ranking.put(
                                auxConcept.getHistoryIndex(),
                                auxConcept.ConceptLearner.internalWindowEvaluator
                                        .getFractionIncorrectlyClassified(this.indexOriginal));
                    }
                }

                if (!ranking.isEmpty()) {
                    if (this.bkgLearner != null
                            && Collections.min(ranking.values())
                                    <= this.bkgLearner.internalWindowEvaluator.getFractionIncorrectlyClassified(
                                            this.bkgLearner.indexOriginal)) {
                        Integer bestKey = getMinKey(ranking);
                        Concept chosen = conceptHistory.historyList.get(bestKey);
                        if (eventsLogFile != null && chosen != null) {
                            logEventLine(
                                    this.lastDriftOn
                                            + ";"
                                            + this.indexOriginal
                                            + ";RECURRING DRIFT;"
                                            + this.evaluator.getFractionIncorrectlyClassified()
                                            + ";"
                                            + conceptHistory.modelsOnWarning.size()
                                            + ";"
                                            + conceptHistory.getNumberOfActiveWarnings()
                                            + ";"
                                            + conceptHistory.modelsOnWarning
                                            + ";N/A;"
                                            + chosen.ensembleIndex);
                        }
                        RCARFBaseLearner extracted = conceptHistory.extractConcept(bestKey);
                        if (extracted != null) {
                            this.bkgLearner = extracted;
                        }
                    } else if (eventsLogFile != null) {
                        logEventLine(
                                this.lastDriftOn
                                        + ";"
                                        + this.indexOriginal
                                        + ";DRIFT TO BKG MODEL;"
                                        + this.evaluator.getFractionIncorrectlyClassified()
                                        + ";"
                                        + conceptHistory.modelsOnWarning.size()
                                        + ";"
                                        + conceptHistory.getNumberOfActiveWarnings()
                                        + ";"
                                        + conceptHistory.modelsOnWarning
                                        + ";N/A;N/A");
                    }
                } else if (eventsLogFile != null) {
                    logEventLine(
                            this.lastDriftOn
                                    + ";"
                                    + this.indexOriginal
                                    + ";DRIFT TO BKG MODEL;"
                                    + this.evaluator.getFractionIncorrectlyClassified()
                                    + ";"
                                    + conceptHistory.modelsOnWarning.size()
                                    + ";"
                                    + conceptHistory.getNumberOfActiveWarnings()
                                    + ";"
                                    + conceptHistory.modelsOnWarning
                                    + ";N/A;N/A");
                }
            }
        }

        private Integer getMinKey(Map<Integer, Double> map) {
            Integer minKey = null;
            double minValue = Double.MAX_VALUE;
            for (Entry<Integer, Double> entry : map.entrySet()) {
                if (entry.getValue() < minValue) {
                    minValue = entry.getValue();
                    minKey = entry.getKey();
                }
            }
            return minKey;
        }

        public double[] getVotesForInstance(Instance instance) {
            DoubleVector vote = new DoubleVector(this.classifier.getVotesForInstance(instance));
            return vote.getArrayRef();
        }
    }

    protected class TrainingRunnable implements Runnable, Callable<Integer> {

        private final RCARFBaseLearner learner;
        private final Instance instance;
        private final double weight;
        private final long instancesSeen;

        public TrainingRunnable(
                RCARFBaseLearner learner, Instance instance, double weight, long instancesSeen) {
            this.learner = learner;
            this.instance = instance;
            this.weight = weight;
            this.instancesSeen = instancesSeen;
        }

        @Override
        public void run() {
            this.learner.trainOnInstance(this.instance, this.weight, this.instancesSeen);
        }

        @Override
        public Integer call() {
            run();
            return 0;
        }
    }

    /**
     * Thread-safe per-ensemble Concept History with optional Least-Used First-Out (LUFO) eviction.
     */
    public static class ConceptHistory implements Serializable {

        private static final long serialVersionUID = 1L;

        public ConcurrentHashMap<Integer, Concept> historyList = new ConcurrentHashMap<Integer, Concept>();
        public AtomicInteger lastID = new AtomicInteger(0);
        public int maxSize = 0;
        public ConcurrentHashMap<Integer, Boolean> modelsOnWarning = new ConcurrentHashMap<Integer, Boolean>();

        public ConceptHistory() {
            this(0);
        }

        public ConceptHistory(int maxSize) {
            this.maxSize = maxSize;
        }

        public synchronized void addConcept(Concept c) {
            // Evict the least-used concept (breaking ties by oldest historyIndex) when LUFO capacity (-n) is reached.
            if (this.maxSize > 0 && this.historyList.size() >= this.maxSize) {
                Integer victimKey = null;
                int minUses = Integer.MAX_VALUE;
                int oldestId = Integer.MAX_VALUE;
                for (Concept existing : this.historyList.values()) {
                    if (existing.timesUsed < minUses
                            || (existing.timesUsed == minUses && existing.historyIndex < oldestId)) {
                        minUses = existing.timesUsed;
                        oldestId = existing.historyIndex;
                        victimKey = existing.historyIndex;
                    }
                }
                if (victimKey != null) {
                    this.historyList.remove(victimKey);
                }
            }
            this.historyList.put(c.historyIndex, c);
        }

        public synchronized RCARFBaseLearner extractConcept(int key) {
            Concept removed = this.historyList.remove(key);
            if (removed == null) {
                return null;
            }
            removed.timesUsed++;
            RCARFBaseLearner learner = removed.getBaseLearner();
            if (learner != null) {
                learner.timesUsed = removed.timesUsed;
            }
            return learner;
        }

        public int getNumberOfActiveWarnings() {
            int count = 0;
            for (Boolean value : this.modelsOnWarning.values()) {
                if (Boolean.TRUE.equals(value)) {
                    count++;
                }
            }
            return count;
        }

        public Set<Entry<Integer, Concept>> getConceptHistoryEntrySet() {
            return this.historyList.entrySet();
        }

        public int nextID() {
            return this.lastID.getAndIncrement();
        }
    }

    public static class Concept implements Serializable {

        private static final long serialVersionUID = 1L;

        protected int ensembleIndex;
        protected int historyIndex;
        protected long createdOn;
        protected long instancesSeen;
        protected double classifiedInstances;
        protected double errorBeforeWarning;
        protected int timesUsed = 0;
        public RCARFBaseLearner ConceptLearner;

        public Concept(
                RCARFBaseLearner conceptLearner,
                long createdOn,
                double classifiedInstances,
                long instancesSeen) {
            this.createdOn = createdOn;
            this.instancesSeen = instancesSeen;
            this.classifiedInstances = classifiedInstances;
            this.ensembleIndex = conceptLearner.indexOriginal;
            this.ConceptLearner = conceptLearner;
        }

        public void addHistoryID(int id) {
            this.historyIndex = id;
        }

        public int getEnsembleIndex() {
            return this.ensembleIndex;
        }

        public int getHistoryIndex() {
            return this.historyIndex;
        }

        public RCARFBaseLearner getBaseLearner() {
            return this.ConceptLearner;
        }

        public void setErrorBeforeWarning(double value) {
            this.errorBeforeWarning = value;
        }
    }

    public static class Window implements Serializable {

        private static final long serialVersionUID = 1L;

        int windowSize;
        int windowDefaultSize;
        int windowIncrements;
        int minWindowSize;
        double decisionThreshold;
        int windowResizePolicy;
        boolean backgroundDynamicWindowsFlag;
        boolean rememberWindowSize;

        public Window(
                int windowSize,
                int windowIncrements,
                int minWindowSize,
                double decisionThreshold,
                boolean rememberWindowSize,
                boolean backgroundDynamicWindowsFlag,
                int windowResizePolicy) {
            this.windowSize = windowSize;
            this.windowDefaultSize = windowSize;
            this.windowIncrements = windowIncrements;
            this.minWindowSize = minWindowSize;
            this.decisionThreshold = decisionThreshold;
            this.backgroundDynamicWindowsFlag = backgroundDynamicWindowsFlag;
            this.windowResizePolicy = windowResizePolicy;
            this.rememberWindowSize = rememberWindowSize;
        }

        public Window copy() {
            return new Window(
                    this.windowSize,
                    this.windowIncrements,
                    this.minWindowSize,
                    this.decisionThreshold,
                    this.rememberWindowSize,
                    this.backgroundDynamicWindowsFlag,
                    this.windowResizePolicy);
        }

        public int getSize() {
            return this.windowSize;
        }

        public void setSize(int windowSize) {
            this.windowSize = windowSize;
        }

        public int getIncrements() {
            return this.windowIncrements;
        }

        public void setIncrements(int windowIncrements) {
            this.windowIncrements = windowIncrements;
        }

        public int getDefaultSize() {
            return this.windowDefaultSize;
        }

        public void setDefaultSize(int windowDefaultSize) {
            this.windowDefaultSize = windowDefaultSize;
        }

        public int getMinSize() {
            return this.minWindowSize;
        }

        public void setMinSize(int minWindowSize) {
            this.minWindowSize = minWindowSize;
        }

        public double getDecisionThreshold() {
            return this.decisionThreshold;
        }

        public void setDecisionThreshold(double decisionThreshold) {
            this.decisionThreshold = decisionThreshold;
        }

        public boolean getRememberSizeFlag() {
            return this.rememberWindowSize;
        }

        public void setRememberSizeFlag(boolean flag) {
            this.rememberWindowSize = flag;
        }

        public int getResizingPolicy() {
            return this.windowResizePolicy;
        }

        public void setResizingPolicy(int value) {
            this.windowResizePolicy = value;
        }

        public boolean getDynamicWindowInOldModelsFlag() {
            return this.backgroundDynamicWindowsFlag;
        }

        public void setDynamicWindowInOldModelsFlag(boolean flag) {
            this.backgroundDynamicWindowsFlag = flag;
        }
    }
}
