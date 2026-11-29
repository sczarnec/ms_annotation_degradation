# MS Annotation Degradation

What's going on. I am on a time crunch so this will not be the cleanest documentation. I will highlight the different files we have throughout the repo. Each file should be well commented with docstrings. I am glad I did this along the way. This repo probably just applies to my annotation corruption/degradation project. However, there are some interesting imaging preprocessing methods in here (like the erosion algorithm).

<br>

Here is a brief abstract of the paper if you really don't know what's going on:

<br>

*This study assesses the risk of inaccurate annotations' effect on using Subject-Specific Transfer Learning (SSTL) for Multiple Sclerosis image segmentation. Progression of the disease is often monitored by classifying whether MRI voxels are part of a lesion. SSTL is a method that fine-tunes separate models on each patient, using their past scans. Radiologist-annotated ground truth masks can exhibit inaccuracies, but that risk if hard to measure. In this study, artificially corrupted annotation conditions are used to assess how incorrect annotations affect SSTL model accuracy. The evidence supported locally corrupted structures as negatively affected regions. Worse corruptions tended to lead to worse accuracy, and longer periods of fine-tuning showed mixed results. The findings suggest that radiologists should carefully consider their objectives and annotate accordingly when using these methods. Additionally, researchers should continue to explore noise reduction techniques.*

<br>

Without further ado:

## Notebooks

This is where the heart of the analysis lives.

### Pre-Analysis

I first took a look at what was in the dataset. This informed decisions about modeling, data prep, and more.

- **01 Inventory**: looks at metrics from patient descriptive data and some scan data
- **02 Role Splits**: splits the groups into pretrain versus fine-tune group based on how many time points per patient (1 = pretrain, >1 = fine tune)
- **03 Lessions**: takes an initial stab at finding lesions in the images and some basic corruptions (these corruptions are outdated from final methods)
- **04 Preprocessing Check**: looked at differences between scans and gave insight into how we would approach making sure scans are somewhat standardized

### Analysis

Last stop in the project. Includes a bunch of visuals and analysis about the final results.

- **00 Quality Checks**: soem checks to make sure output is what is expected and I didn't miss anything
- **01 Reg vs Floor**: analysis of floor pretrained inference versus regular uncorrupted fine tuning
- **02 Degradation Main**: main analysis of corruption condition fine tuning versus regular uncorrupted fine tuning
- **03 Removal Impact**: analyzes how metrics get worse as corruption levels get worse
- **04 Epochs**: analyzes how metrics get worse as fine tuning trains longer
- **05 Secondary Metrics**: analyzes how dice, precision, and sensitivity differ from floor pretrained inference versus regular uncorrupted fine tuning
- **06 Footprint**: some further analysis on the footprint metrics versus rest of scan
- **07 Paper Figures**: some prettier versions of scans from the others that were used in my final paper

## src

Source code. It's a lot.

### Analysis

- **analysis.py**: helper functions for analysis notebooks

### Data

Data preprocessing functions and classes.

- **dataset.py**: augmentation functions, data loaders, and building cache function.
- **manifest.py**: build the folds and group layout stuff.
- **preprocessing.py**: random preprocessing stuff, mainly normalization tools.

### Degradation

Corruption (i used to call them degradations) fucntions and stuff.

- **conditions.py**: main file that applies conditions and introduces their classes.
- **erosion.py**: really cool function that has logic for eroding lesions.

### Evaluation

Inference and metrics to evaluate inference.

- **metrics.py**: contains logic for each metric and function to compute them all.
- **predict.py**: stuff for running inference on model and predicting/saving probs.

### Experiment

Stuff for fine-tuning experimental runs

- **runner.py**: big parent function and others to run experimental conditions and save results.
- **tracking.py**: mlflow logic that i really never used. Should still mostly work though. Might be missing some metrics for analysis.

### Fine-tune

Fine tuning functions for running the pytorch.

- **data.py**: class and functions to load the baseline data for our conditions.
- **loop.py**: fine tuning session loop and metric saving.
- **pipeline.py**: functions to run a condition and class to hold results.

### Model

Pretrained model architecture and training.

- **architecture.py**: establish our MONAI BasicUnet.
- **train.py**: pytorch logic for fitting our pretrained model on train and validation data.

### Scripts

Scipts that ran shit.

- **build_cache_experiment.py**: built the data cache for experiment runs. Need to run this before running experiments.
- **build_cache_pretrain.py**: built the data cache for pretraining. Need to run this before running pretrain.
- **collect_results.py**: after a run, this collects the data from saved locations and creates a nice summary table.
- **data_prep.py**: builds the manifest and everything we need for caching and runs. First step.
- **footprint_reference.py**: i screwed up and forgot to record uncorrupted pretraining footprint results at each checkpoint epoch for analysis. This was to re-run just that uncorrupted experimental condition and record results for the footprint.
- **make_conditions.py**: builds the conditions we need for experimental run.
- **pretrain.py**: runs the pretraining.
- **run_experiment.py**: runs out experimental fine tuning and records results.
- **threshold_sweep.py**: evaluated validation dice at different levels of voxel classification thresholds (based on predicted probabilities). Meant to choose the best threshold for experimental analysis.
- **track_runs.py**: log experiments to mlflow.

## Configs and Params

I put configs in these config and params files. These contained important variables/settings/parameters pertaining to directories, seeds, analysis parameters, model hyperparameters, preprocessing parameters, and more.

- **config.py**: class with directory info as well as standard seeds.
- **params.yaml**: preprocessing, data, pretrain, experimental, and some other important parameters for running things.
- **analysis_params.yaml**: for analysis notebooks, this reads which conditions we are analyzing.
