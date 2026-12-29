# RCARF (MOA 2017.06 & 2024.07)

[![CI](https://github.com/cetrulin/RCARF/actions/workflows/ci.yml/badge.svg)](https://github.com/cetrulin/RCARF/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

MOA implementation of **RCARF** (Recurring Concepts Adaptive Random Forest), **EvolvingRCARF**, and the early **EPCH** (Evolving Pool of Classifiers with History) prototypes from the PhD thesis *Adaptive Algorithms For Classification On High-Frequency Data Streams: Application To Finance*.

`EPCH` here is an early prototype of **GroCH** (prior to the `NA` and `GroCH` renames). For the maintained **GroCH** implementation (MOA 2024.07, CapyMOA, and GNG), see [groch-moa](https://github.com/cetrulin/groch-moa).

## Repository Layout

```text
src/
└── moa/
    ├── classifiers/
    │   ├── core/driftdetection/
    │   │   └── EvolvingADWINChangeDetector.java
    │   └── meta/
    │       ├── RCARF.java
    │       ├── EvolvingRCARF.java
    │       ├── RecurringConceptsAdaptiveRandomForest.java
    │       ├── EPCHsingle.java
    │       └── EPCH.java
    └── evaluation/
        └── DynamicWindowClassificationPerformanceEvaluator.java
```

- `RCARF`: Base-learner agnostic (`-l`) recurring-concept ensemble using dynamically resized comparison windows, configurable drift decision modes (`-k 0|1|2`), and optional LUFO Concept History bounding (`-n`).
- `EvolvingRCARF`: Assigns heterogeneous ADWIN drift and warning sensitivities across ensemble slots through `EvolvingADWINChangeDetector` (backed by MOA's built-in `ADWIN` estimator).
- `RecurringConceptsAdaptiveRandomForest`: Earlier `ARFHoeffdingTree`-specific version of `RCARF` kept for reference.
- `EPCHsingle` / `EPCH`: Historical prototypes of GroCH preserved from the thesis codebase (require `moa.classifiers.igngsvm.gng.*`, `moa.classifiers.lazy.neighboursearch.*`, `moa.classifiers.meta.MahalanobisDistanceSingleMatrix`, and `weka.core.*` from `groch-moa` tag `v0.5-moa2017.06`).

## Requirements

- **MOA 2017.06** or **MOA 2024.07** (`nz.ac.waikato.cms.moa:moa:2017.06` or `2024.07.0` on Maven Central, or release bundles from [SourceForge](https://sourceforge.net/projects/moa-datastream/files/MOA/))
- **JDK 8+** (JDK 21+ when running against MOA 2024.07 fat JARs)

## Build & Run

Compile the RCARF classes with UTF-8 source encoding:

```bash
mkdir -p build
javac -encoding UTF-8 -cp "path/to/moa.jar:path/to/lib/*" -d build \
  src/moa/evaluation/DynamicWindowClassificationPerformanceEvaluator.java \
  src/moa/classifiers/core/driftdetection/EvolvingADWINChangeDetector.java \
  src/moa/classifiers/meta/RCARF.java \
  src/moa/classifiers/meta/EvolvingRCARF.java \
  src/moa/classifiers/meta/RecurringConceptsAdaptiveRandomForest.java
```

Run `RCARF` with `moa.DoTask`:

```bash
java -Xmx2g -cp "build:path/to/moa.jar:path/to/lib/*" moa.DoTask \
  "EvaluatePrequential -l (meta.RCARF -s 10 -j 1 -k 2 -n 20) -s (generators.SEAGenerator) -i 10000 -f 1000"
```

Main `RCARF` options:
- `-l`: Base learner (default `trees.ARFHoeffdingTree -e 2000000 -g 50 -c 0.01`)
- `-s`: Ensemble size (default `10`)
- `-j`: Worker threads (`0`/`1` = single-threaded for bit-exact reproducibility across runs, `-1` = available CPU cores)
- `-k`: Drift decision mode (`0` = always switch, `1` = false alarm if background learner is unready, `2` = also false alarm if active model has lowest window error)
- `-n`: Maximum Concept History size with LUFO eviction (`0` = unlimited; set `> 0` on long streams to bound per-step evaluation cost during warnings)
- `-r`: Disable recurring concept retrieval (reverts to standard ARF drift resets; shadows `AbstractClassifier.randomSeedOption` (`-r`) on the MOA CLI, so set the classifier seed via `setRandomSeed(int)` or task/stream seed flags)
- `-e`: Optional file path to export warning and drift event logs (disabled when empty or when `-g` is set)

## Tests

Compile and run the self-contained regression checks with assertions enabled (`-ea`):

```bash
javac -encoding UTF-8 -cp "build:path/to/moa.jar:path/to/lib/*" -d build tests/RCARFTest.java
java -ea -cp "build:path/to/moa.jar:path/to/lib/*" RCARFTest
```

## Reproducibility Notes

- Commit `fdbdc49` preserves bit-exact parity with the original thesis snapshots while fixing thread-safety and static `ConceptHistory` sharing.
- Later commits on `master` include deep concept copying, aligned dynamic window error comparisons (`Integer.equals` for windows above 127), `EvolvingADWINChangeDetector` delegation to MOA's `ADWIN`, serialization support (`copy()`), resource cleanup, and active `timesUsed` tracking for LUFO eviction (`-n`).
