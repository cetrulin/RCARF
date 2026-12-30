/*
 *    RCARFTest.java
 *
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
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import java.io.File;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.Map;
import moa.classifiers.core.driftdetection.EvolvingADWINChangeDetector;
import moa.classifiers.meta.EvolvingRCARF;
import moa.classifiers.meta.RCARF;
import moa.classifiers.meta.RecurringConceptsAdaptiveRandomForest;
import moa.core.InstanceExample;
import moa.evaluation.DynamicWindowClassificationPerformanceEvaluator;
import moa.streams.generators.SEAGenerator;

/**
 * Self-contained regression suite for RCARF, EvolvingRCARF,
 * RecurringConceptsAdaptiveRandomForest, EvolvingADWINChangeDetector, and
 * DynamicWindowClassificationPerformanceEvaluator (run with {@code java -ea RCARFTest}).
 */
public class RCARFTest {

    private static Instance[] recurringStream(int n) {
        SEAGenerator gen = new SEAGenerator();
        gen.functionOption.setValue(1);
        gen.instanceRandomSeedOption.setValue(42);
        gen.prepareForUse();
        Instance[] data = new Instance[n];
        for (int i = 0; i < n; i++) {
            Instance inst = gen.nextInstance().getData().copy();
            if (((i / 500) % 2) == 1) {
                inst.setClassValue(1.0 - inst.classValue());
            }
            data[i] = inst;
        }
        return data;
    }

    private static int inspectMaxTimesUsed(Object learnerObj) throws Exception {
        int maxUsed = 0;
        Field chField = learnerObj.getClass().getDeclaredField("conceptHistory");
        chField.setAccessible(true);
        Object ch = chField.get(learnerObj);
        if (ch != null) {
            Method entriesMethod = ch.getClass().getMethod("getConceptHistoryEntrySet");
            Iterable<?> entries = (Iterable<?>) entriesMethod.invoke(ch);
            for (Object entryObj : entries) {
                Map.Entry<?, ?> e = (Map.Entry<?, ?>) entryObj;
                Object concept = e.getValue();
                Field tu = concept.getClass().getDeclaredField("timesUsed");
                tu.setAccessible(true);
                maxUsed = Math.max(maxUsed, tu.getInt(concept));
            }
        }
        Field ensField = learnerObj.getClass().getDeclaredField("ensemble");
        ensField.setAccessible(true);
        Object[] ens = (Object[]) ensField.get(learnerObj);
        if (ens != null) {
            for (Object slot : ens) {
                Field tu = slot.getClass().getDeclaredField("timesUsed");
                tu.setAccessible(true);
                maxUsed = Math.max(maxUsed, tu.getInt(slot));
            }
        }
        return maxUsed;
    }

    public static void main(String[] args) throws Exception {
        Instance[] data = recurringStream(2000);
        InstancesHeader hdr = new InstancesHeader(data[0].dataset());

        // 1. EvolvingADWINChangeDetector: pre-input delta access, change flag reset, and .copy()
        EvolvingADWINChangeDetector det = new EvolvingADWINChangeDetector(0.01);
        assert Math.abs(det.getDelta() - 0.01) < 1e-12 : "getDelta before input failed";
        det.setDelta(0.05);
        assert Math.abs(det.getDelta() - 0.05) < 1e-12 : "setDelta before input failed";
        boolean sawChange = false;
        boolean clearedAfterChange = false;
        for (int i = 0; i < 200; i++) {
            det.input(0.0);
        }
        for (int i = 0; i < 200; i++) {
            det.input(1.0);
            if (det.getChange()) {
                sawChange = true;
            } else if (sawChange) {
                clearedAfterChange = true;
            }
        }
        assert sawChange : "Expected ADWIN change detection";
        assert clearedAfterChange : "isChangeDetected stayed stuck true";
        EvolvingADWINChangeDetector detCopy = (EvolvingADWINChangeDetector) det.copy();
        assert Math.abs(detCopy.getDelta() - 0.05) < 1e-12 : "Detector copy lost delta";
        det.resetLearning();
        assert !det.getChange() : "resetLearning did not clear isChangeDetected";

        // 2. DynamicWindowClassificationPerformanceEvaluator: pre-added models, error direction, and Integer > 127
        DynamicWindowClassificationPerformanceEvaluator ev =
                new DynamicWindowClassificationPerformanceEvaluator(
                        200, 5, 50, 0.2, 0.65, true, 0, 0, "test");
        ev.reset();
        ev.addModel(1, 0.2, 180);
        double[] correctVote = new double[] {0.0, 0.0};
        correctVote[(int) data[0].classValue()] = 1.0;
        ev.addResult(new InstanceExample(data[0]), correctVote);
        assert ev.containsIndex(0) && ev.containsIndex(1) : "First addResult wiped pre-added model";
        assert ev.getWindowSize(0) == 205 : "Expected window growth > 127 to 205, got " + ev.getWindowSize(0);
        assert Math.abs(ev.getTotalWeightObserved() - 1.0) < 1e-12 : "Expected totalWeightObserved == 1.0";
        Instance weighted = data[0].copy();
        weighted.setWeight(3.0);
        ev.addResult(new InstanceExample(weighted), correctVote);
        assert Math.abs(ev.getTotalWeightObserved() - 4.0) < 1e-12 : "Expected totalWeightObserved == 4.0";
        assert ev.getFractionCorrectlyClassified(0) <= 1.0 && ev.getFractionIncorrectlyClassified(0) >= 0.0
                : "Weighted accuracy exceeded [0, 1]";

        // 3. EvolvingRCARF with ensembleSize < 5, no stray default log file, and .copy() serialization
        File defaultLog = new File("./RCARF_events_log.txt");
        defaultLog.delete();
        EvolvingRCARF ev3 = new EvolvingRCARF();
        ev3.ensembleSizeOption.setValue(3);
        ev3.numberOfJobsOption.setValue(1);
        ev3.setRandomSeed(42);
        ev3.setModelContext(hdr);
        ev3.prepareForUse();
        ev3.resetLearning();
        for (int i = 0; i < 600; i++) {
            ev3.getVotesForInstance(data[i].copy());
            ev3.trainOnInstance(data[i].copy());
        }
        assert !defaultLog.exists() : "Unexpected stray default events log file created";
        EvolvingRCARF ev3Copy = (EvolvingRCARF) ev3.copy();
        assert ev3Copy != null && ev3Copy.getVotesForInstance(data[0].copy()).length > 0 : "EvolvingRCARF.copy() failed";

        // 4. Per-instance ConceptHistory isolation, LUFO timesUsed tracking, and RCARF.copy()
        RCARF a = new RCARF();
        RCARF b = new RCARF();
        for (RCARF r : new RCARF[] {a, b}) {
            r.ensembleSizeOption.setValue(4);
            r.numberOfJobsOption.setValue(1);
            r.maxConceptHistorySizeOption.setValue(2);
            r.setRandomSeed(42);
            r.warningDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.01");
            r.driftDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.001");
            r.setModelContext(hdr);
            r.prepareForUse();
            r.resetLearning();
        }
        for (Instance inst : data) {
            a.trainOnInstance(inst.copy());
            b.trainOnInstance(inst.copy());
        }
        assert inspectMaxTimesUsed(a) > 0 : "Expected LUFO timesUsed increment on recurring retrieval";
        Method measMethod = RCARF.class.getDeclaredMethod("getModelMeasurementsImpl");
        measMethod.setAccessible(true);
        assert ((Object[]) measMethod.invoke(a)).length == 4 : "Expected 4 RCARF telemetry measurements";
        StringBuilder desc = new StringBuilder();
        a.getModelDescription(desc, 0);
        assert desc.toString().contains("RCARF") : "Expected non-empty RCARF model description";
        RCARF aCopy = (RCARF) a.copy();
        assert aCopy != null && aCopy.getVotesForInstance(data[0].copy()).length > 0 : "RCARF.copy() failed";

        // 5. High-contention multi-threaded RCARF (-j 4) + RecurringConceptsAdaptiveRandomForest (.copy() + LUFO)
        RCARF mt = new RCARF();
        mt.ensembleSizeOption.setValue(8);
        mt.numberOfJobsOption.setValue(4);
        mt.setRandomSeed(42);
        mt.warningDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.05");
        mt.driftDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.02");
        mt.setModelContext(hdr);
        mt.prepareForUse();
        mt.resetLearning();
        for (int i = 0; i < data.length; i++) {
            mt.getVotesForInstance(data[i].copy());
            mt.trainOnInstance(data[i].copy());
        }
        assert ((Object[]) measMethod.invoke(mt)).length == 4 : "Expected multithreaded RCARF measurements";
        mt.numberOfJobsOption.setValue(1);
        mt.trainOnInstance(data[0].copy());
        mt.closeResources();

        RecurringConceptsAdaptiveRandomForest legacy = new RecurringConceptsAdaptiveRandomForest();
        legacy.ensembleSizeOption.setValue(4);
        legacy.numberOfJobsOption.setValue(2);
        legacy.maxConceptHistorySizeOption.setValue(2);
        legacy.rememberConceptWindowOption.set();
        legacy.setRandomSeed(42);
        legacy.warningDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.01");
        legacy.driftDetectionMethodOption.setValueViaCLIString("ADWINChangeDetector -a 0.001");
        legacy.setModelContext(hdr);
        legacy.prepareForUse();
        legacy.resetLearning();
        for (Instance inst : data) {
            legacy.getVotesForInstance(inst.copy());
            legacy.trainOnInstance(inst.copy());
        }
        assert inspectMaxTimesUsed(legacy) > 0 : "Expected LUFO timesUsed increment in legacy RCARF";
        RecurringConceptsAdaptiveRandomForest legacyCopy =
                (RecurringConceptsAdaptiveRandomForest) legacy.copy();
        assert legacyCopy != null && legacyCopy.getVotesForInstance(data[0].copy()).length > 0
                : "RecurringConceptsAdaptiveRandomForest.copy() failed";
        legacyCopy.trainOnInstance(data[0].copy());
        legacy.closeResources();
        legacyCopy.closeResources();

        System.out.println("All RCARF tests passed.");
    }
}
