# Literature search for the review (task 6.6)

*Run on 2026-12-05. The review itself is section 2.4 of [`report.md`](report.md). This file records how the papers were found and chosen, so the search can be checked and repeated.*

## Questions

- **L1.** How do selective classifiers for deep networks score confidence, and what does each method cost at test time?
- **L2.** Which methods use the checkpoints of one training run, and how do they choose which ones?
- **L3.** Can a subset of an ensemble match the whole, and how are subsets chosen?
- **L4.** What is known about the early phase of training, the stage our start rules try to detect?

## Sources

1. **OpenAlex** (openalex.org), through its API: each query below searched titles and abstracts, `https://api.openalex.org/works?filter=title_and_abstract.search:<query>&sort=cited_by_count:desc&per-page=25`. The 25 most-cited records of each query were screened on their titles, and on their abstracts where the title wasn't enough. Sorting by citations favours established work; the forward snowballing covers recent work.
2. **Forward snowballing:** every paper that Semantic Scholar listed as citing SPTD (`https://api.semanticscholar.org/graph/v1/paper/arXiv:2205.13532/citations`).
3. **Backward snowballing:** every work SPTD reviews in its section 2.1, and its baselines (section 4.1), from the arXiv v4 HTML.
4. **Other sources:** works known to the authors, screened with the same criteria.

Semantic Scholar's keyword search was tried first and dropped: it refused most requests (HTTP 429), and its top results for "selective classification deep neural networks" were mostly off topic. DBLP refused automated requests.

## Criteria

A record is included if it is peer-reviewed (conference, journal or workshop) or cited by SPTD, and falls in one of four groups:

- **C1** a confidence or abstention method for deep classifiers, or a study of how such methods are evaluated or compare
- **C2** uses the checkpoints or per-epoch behaviour of one training run, to ensemble predictions or to score predictions or examples
- **C3** selects a fixed subset of trained models (ensemble pruning or selection), or measures ensemble diversity for that purpose
- **C4** characterizes the early phase of deep network training

Otherwise it is excluded, with the first reason that applies:

- **D** duplicate of a record already screened
- **X0** machine learning, but meets no inclusion criterion
- **X1** outside machine learning
- **X2** an application to one domain
- **X3** another output or task: regression, time series, segmentation, detection, clustering, prediction sets, language models
- **X4** another learning problem as the main subject (out-of-distribution detection, adversarial robustness, fairness or spurious correlations, privacy, label noise, semi-supervised or active learning, knowledge distillation, data pruning or distillation, model compression, federated learning, per-input model selection, calibration)
- **X5** not deep networks, or learning theory without a method for them
- **X6** neither peer-reviewed nor cited by SPTD

## Counts

| Source | Screened | Duplicates | Included |
|---|---|---|---|
| Q1 `"selective classification"` | 25 | 0 | 6 |
| Q2 `"selective prediction" AND (neural OR deep)` | 25 | 1 | 3 |
| Q3 `"reject option" AND (neural OR deep)` | 25 | 3 | 3 |
| Q4 `"snapshot ensemble" OR "snapshot ensembles" OR "checkpoint ensemble" OR "checkpoint ensembles"` | 25 | 0 | 4 |
| Q5 `"training dynamics" AND (uncertainty OR confidence OR difficulty)` | 25 | 1 | 1 |
| Q6 `"ensemble pruning" OR "ensemble selection" OR "selective ensemble"` | 25 | 0 | 5 |
| Q7 `"early phase of training" OR "critical learning periods" OR "early phase of neural network training" OR "early training dynamics"` | 25 | 1 | 4 |
| Forward snowballing | 31 | 1 | 5 |
| Backward snowballing | 31 | 9 | 7 |
| Other sources | 5 | 0 | 5 |
| **All** | **242** | **16** | **43** |

242 records screened, 16 of them duplicates: 226 distinct works, of which 43 are included: 21 in C1, 10 in C2, 8 in C3, 4 in C4.

## Every screened record, with its decision

### Q1: `"selective classification"` (349 records; the 25 most cited)

1. **C1** Selective Classification for Deep Neural Networks (2017)
2. **X5** On the Foundations of Noise-free Selective Classification (2010) — learning theory of selective classification
3. **C1** SelectiveNet: A Deep Neural Network with an Integrated Reject Option (2019)
4. **X1** International Paralympic Committee position stand—background and scientific principles of classification in Paralympic sport (2009)
5. **C1** Self-Adaptive Training: beyond Empirical Risk Minimization (2020)
6. **X2** Selective Classification for Improved Robustness of Myoelectric Control Under Nonideal Conditions (2011)
7. **X3** Conformal Prediction with Large Language Models for Multi-Choice Question Answering (2023)
8. **C1** Deep Gamblers: Learning to Abstain with Portfolio Theory (2019)
9. **X1** Identification and Validation of Reference Genes for Transcript Normalization in Strawberry (Fragaria × ananassa) Defense Responses (2013)
10. **X2** Validation of a Selective Ensemble-Based Classification Scheme for Myoelectric Control Using a Three-Dimensional Fitts' Law Test (2012)
11. **X1** Effect of vortex finder diameter on the performance of a novel hydrocyclone separator (2014)
12. **X4** CMW-Net: Learning a Class-Aware Sample Weighting Mapping for Robust Deep Learning (2023) — label noise
13. **C1** Overcoming Common Flaws in the Evaluation of Selective Classification Systems (2024)
14. **X1** Selective classification and quantification model of C&D waste from material resources consumed in residential building construction (2013)
15. **X4** Selective Classification Can Magnify Disparities Across Groups (2021) — fairness
16. **X1** Cardiovascular factors in Alzheimer's disease (1998)
17. **X4** Resisting Adversarial Attacks Using Gaussian Mixture Variational Autoencoders (2019) — adversarial
18. **X4** MaskTune: Mitigating Spurious Correlations by Forcing to Explore (2022) — spurious correlations
19. **X5** Active learning via perfect selective classification (2012) — learning theory (active learning)
20. **X5** Agnostic Selective Classification (2011) — learning theory
21. **C1** Selective Classification via One-Sided Prediction (2020)
22. **X2** Uncertainty Quantification and Interpretability for Clinical Trial Approval Prediction (2024)
23. **X1** Minimum fluidization velocities in beds of mixed solids (1978)
24. **X1** Critical review and recent advances of 2D materials-Based gas sensors for food spoilage detection (2022)
25. **X2** Automated Speech Analysis for Risk Detection of Depression, Anxiety, Insomnia, and Fatigue: Algorithm Development and Validation Study (2024)

### Q2: `"selective prediction" AND (neural OR deep)` (272 records; the 25 most cited)

1. **D** SelectiveNet: A Deep Neural Network with an Integrated Reject Option (2019) — SelectiveNet, Q1
2. **C1** Revisiting the Evaluation of Uncertainty Estimation and Its Application to Explore Model Complexity-Uncertainty Trade-Off (2020)
3. **X1** Catalytic Control in Cyclizations: From Computational Mechanistic Understanding to Selectivity Prediction (2016)
4. **X3** Short-term wind speed prediction using time varying filter-based empirical mode decomposition and group method of data handling-based hybrid model (2020)
5. **C1** What Can We Learn From The Selective Prediction And Uncertainty Estimation Performance Of 523 Imagenet Classifiers (2023)
6. **X2** Large-scale comparison of machine learning methods for profiling prediction of kinase inhibitors (2024)
7. **X3** VASP: An autoencoder-based approach for multivariate anomaly detection and robust time series prediction with application in motorsport (2021)
8. **X4** A framework for benchmarking class-out-of-distribution detection and its application to ImageNet (2023) — out-of-distribution detection
9. **X3** Selective-LAMA: Selective Prediction for Confidence-Aware Evaluation of Language Models (2023)
10. **X1** Using Data Science for Mechanistic Insights and Selectivity Predictions in a Non-Natural Biocatalytic Reaction (2023)
11. **X2** A unified pre-trained deep learning framework for cross-task reaction performance prediction and synthesis planning (2025)
12. **X3** Selective Prediction-Set Models with Coverage Rate Guarantees (2021) — prediction sets
13. **X2** Integrating a multitask graph neural network with DFT calculations for site-selectivity prediction of arenes and mechanistic knowledge generation (2025)
14. **X3** SelectSeg: Uncertainty-based selective training and prediction for accurate crack segmentation under limited data and noisy annotations (2025)
15. **X2** Explainable machine-learning predictions for catalysts in CO 2 -assisted propane oxidative dehydrogenation (2024)
16. **X2** PMF-CPI: assessing drug selectivity with a pretrained multi-functional model for compound–protein interactions (2023)
17. **X2** Monte-Carlo Frequency Dropout for Predictive Uncertainty Estimation in Deep Learning (2024)
18. **X3** Risk-Controlled Selective Prediction for Regression Deep Neural Network Models (2020)
19. **X2** Artificial Neural Network Prediction of Viruses in Shellfish (2005)
20. **X2** InsightSleepNet: the interpretable and uncertainty-aware deep learning network for sleep staging using continuous Photoplethysmography (2024)
21. **X2** Quantifying the reliability gap in cross-domain plant disease classification: benchmarking the limited efficacy of standard mitigation techniques under controlled-to-field shift (2026)
22. **X2** A meta-learning approach for selectivity prediction in asymmetric catalysis (2025)
23. **X2** Homogeneous catalyst graph neural network: A human-interpretable graph neural network tool for ligand optimization in asymmetric catalysis (2025)
24. **C1** Uncertainty Quantification via Stable Distribution Propagation (2024) — propagates input uncertainty; evaluated on selective prediction
25. **X2** Closed circuit artificial ıntelligence model named morgaf for childhood onset systemic lupus erythematosus diagnosis (2025)

### Q3: `"reject option" AND (neural OR deep)` (99 records; the 25 most cited)

1. **D** Selective Classification for Deep Neural Networks (2017) — Q1
2. **D** SelectiveNet: A Deep Neural Network with an Integrated Reject Option (2019) — SelectiveNet, Q1
3. **X1** Visual attention for solving multiple-choice science problem: An eye-tracking analysis (2011)
4. **X5** To reject or not to reject: that is the question-an answer in case of neural classifiers (2000) — shallow neural classifiers
5. **X5** A method for improving classification reliability of multilayer perceptrons (1995) — shallow neural classifiers
6. **X1** Neural mechanisms of dissonance: An fMRI investigation of choice justification (2012)
7. **X2** Wafer Map Defect Patterns Classification using Deep Selective Learning (2020)
8. **X2** Fine-grained TLS services classification with reject option (2022)
9. **X2** A Two-Stage System for Arabic Handwritten Digit Recognition Tested on a New Large Database. (2007)
10. **X2** Exploiting time series of Sentinel-1 and Sentinel-2 to detect grassland mowing events using deep learning with reject region (2022)
11. **X2** Credit Card Default Risk Tiering with Probability Calibration and Uncertainty-Driven Rejection: A Reproducible Study on the UCI Credit Card Clients Dataset (2023)
12. **X6** Deep-RBF Networks Revisited: Robust Classification with Rejection (2018) — arXiv only
13. **C1** Survey on Leveraging Uncertainty Estimation Towards Trustworthy Deep Neural Networks: The Case of Reject Option and Post-training Processing (2025)
14. **X5** Interpretable machine learning with reject option (2018) — prototype models
15. **C1** A Model-Agnostic Heuristics for Selective Classification (2023)
16. **X2** Towards a Reliable Hierarchical Android Malware Detection Through Image-based CNN (2023)
17. **D** Risk-Controlled Selective Prediction for Regression Deep Neural Network Models (2020) — Q2
18. **X2** A fairness-focused approach to recidivism prediction: implications for accuracy, trust, and equity (2025)
19. **C1** Towards Reliable Learning for High Stakes Applications (2019)
20. **X5** An adaptive reject option for LVQ classifiers (1995) — LVQ
21. **X2** Robust Motor Imagery Tasks Classification Approach Using Bayesian Neural Network (2023)
22. **X2** Modeling Uncertainty in Predicting Emotional Attributes from Spontaneous Speech (2020)
23. **X2** AI-Based Multi Sensor Fusion for Smart Decision Making: A Bi-Functional System for Single Sensor Evaluation in a Classification Task (2021)
24. **X2** Speech Emotion Recognition with a Reject Option (2019)
25. **X3** Selective clustering for representative paintings selection (2019)

### Q4: `"snapshot ensemble" OR "snapshot ensembles" OR "checkpoint ensemble" OR "checkpoint ensembles"` (218 records; the 25 most cited)

1. **C2** Snapshot Ensembles: Train 1, get M for free (2017)
2. **C2** Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs (2018)
3. **X1** Optimal rotary control of the cylinder wake using proper orthogonal decomposition reduced-order model (2005)
4. **X2** Classification of Alzheimer’s Disease Using Ensemble of Deep Neural Networks Trained Through Transfer Learning (2021)
5. **X1** Three-Dimensional Transonic Aeroelasticity Using Proper Orthogonal Decomposition-Based Reduced-Order Models (2003)
6. **X2** A Hybrid Ensemble Deep Learning Approach for Early Prediction of Battery Remaining Useful Life (2023)
7. **X1** Geometric Filtration Using Proper Orthogonal Decomposition for Aerodynamic Design Optimization (2010)
8. **X3** Deep Confidence: A Computationally Efficient Framework for Calculating Reliable Prediction Errors for Deep Neural Networks (2018) — regression
9. **X2** Lung Sound Classification Using Snapshot Ensemble of Convolutional Neural Networks (2020)
10. **X2** Short-term runoff prediction using deep learning multi-dimensional ensemble method (2022)
11. **X2** Residual LSTM based short-term load forecasting (2023)
12. **X2** Classification of lung nodules in CT scans using three-dimensional deep convolutional neural networks with a checkpoint ensemble method (2018)
13. **C2** Checkpoint Ensembles: Ensemble Methods from a Single Training Process (2017)
14. **X2** A deep learning model for classifying human facial expressions from infrared thermal images (2021)
15. **X4** Efficient Knowledge Distillation from Model Checkpoints (2022) — knowledge distillation
16. **X2** A new ensemble convolutional neural network with diversity regularization for fault diagnosis (2020)
17. **C2** Snapshot boosting: a fast ensemble framework for deep neural networks (2019)
18. **X2** Multi-representational learning for Offline Signature Verification using Multi-Loss Snapshot Ensemble of CNNs (2019)
19. **X2** A Lightweight Channel and Time Attention Enhanced 1D CNN Model for Environmental Sound Classification (2024)
20. **X1** Representative volume elements for matrix-inclusion composites - a computational study on the effects of an improper treatment of particles intersecting the boundary and the benefits of periodizing the ensemble (2021)
21. **X1** Application of SPIV in turbomachinery (2006)
22. **X2** Image Classification of Wheat Rust Based on Ensemble Learning (2022)
23. **X2** Multi-layer defense algorithm against deep reinforcement learning-based intruders in smart grids (2022)
24. **X2** Breast cancer classification using snapshot ensemble deep learning model and t-distributed stochastic neighbor embedding (2022)
25. **X1** Steady supersonic flow-field predictions using proper orthogonal decomposition technique (2008)

### Q5: `"training dynamics" AND (uncertainty OR confidence OR difficulty)` (284 records; the 25 most cited)

1. **C2** Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics (2020)
2. **X3** Disentangling Monocular 3D Object Detection (2019)
3. **X3** NGBoost: Natural Gradient Boosting for Probabilistic Prediction (2020)
4. **D** NGBoost: Natural Gradient Boosting for Probabilistic Prediction (2019) — arXiv version of the record above
5. **X4** Understanding and Improving Knowledge Distillation (2020) — knowledge distillation
6. **X4** Towards Lossless Dataset Distillation via Difficulty-Aligned Trajectory Matching (2024) — dataset distillation
7. **X4** PLATON: Pruning Large Transformer Models with Upper Confidence Bound of Weight Importance (2022) — model compression
8. **X5** Dynamics and Generalization Ability of LVQ Algorithms (2007)
9. **X0** Repulsive Deep Ensembles are Bayesian (2021) — Bayesian inference with repulsive ensembles; no selection
10. **X4** Large-scale Dataset Pruning with Dynamic Uncertainty (2024) — data pruning
11. **X4** D2 Pruning: Message Passing for Balancing Diversity and Difficulty in Data Pruning (2024) — data pruning
12. **X3** Disentangling Monocular 3D Object Detection: From Single to Multi-Class Recognition (2020)
13. **X2** Noisy-Labeled NER with Confidence Estimation (2021)
14. **X0** Temperature check: theory and practice for training models with softmax-cross-entropy losses (2023)
15. **X4** Two Wrongs Don’t Make a Right: Combating Confirmation Bias in Learning with Label Noise (2023) — label noise
16. **X0** Regularizing Neural Networks via Minimizing Hyperspherical Energy (2020)
17. **X3** Your Group-Relative Advantage Is Biased (2026)
18. **X1** Perfil de ingreso y problemas de adaptación del alumnado universitario según la perspectiva del profesorado//Profile of income and problems of adaptation of the university student according to the perspective of the teacher (2019)
19. **X4** MarginMatch: Improving Semi-Supervised Learning with Pseudo-Margins (2023) — semi-supervised learning
20. **X3** Dual Cross-Image Semantic Consistency With Self-Aware Pseudo Labeling for Semi-Supervised Medical Image Segmentation (2025)
21. **X5** Early alignment in two-layer networks training is a two-edged sword (2024) — two-layer networks
22. **X4** TiDAL: Learning Training Dynamics for Active Learning (2023) — active learning
23. **X3** Analysis of Deep Image Prior and Exploiting Self-Guidance for Image Reconstruction (2025)
24. **X2** Fundus Image-Label Pairs Synthesis and Retinopathy Screening via GANs With Class-Imbalanced Semi-Supervised Learning (2023)
25. **X3** SCRIBE: Structured Mid-Level Supervision for Tool-Using Language Models (2026)

### Q6: `"ensemble pruning" OR "ensemble selection" OR "selective ensemble"` (1739 records; the 25 most cited)

1. **C3** Ensemble selection from libraries of models (2004)
2. **X0** Learning similarity with cosine similarity ensemble (2015)
3. **X1** Cortical layer–specific critical dynamics triggering perception (2019)
4. **X0** The Shapley Value in Machine Learning (2022)
5. **X4** From dynamic classifier selection to dynamic ensemble selection (2007) — dynamic (per-input) selection
6. **X2** Ultra-Short-Term Industrial Power Demand Forecasting Using LSTM Based Hybrid Ensemble Learning (2019)
7. **C3** An Analysis of Ensemble Pruning Techniques Based on Ordered Aggregation (2009)
8. **X1** NMR Characterization of Long-Range Order in Intrinsically Disordered Proteins (2010)
9. **C3** Ensemble Pruning Via Semi-definite Programming (2006)
10. **X2** A hybrid ensemble pruning approach based on consensus clustering and multi-objective evolutionary algorithm for sentiment classification (2017)
11. **X4** META-DES: A dynamic ensemble selection framework using meta-learning (2014) — dynamic selection
12. **X1** Selective ensembles in supported palladium sulfide nanoparticles for alkyne semi-hydrogenation (2018)
13. **X4** LibD3C: Ensemble classifiers with a clustering and dynamic selection strategy (2013) — dynamic selection
14. **X0** Cost-sensitive KNN classification (2019)
15. **X4** A probabilistic model of classifier competence for dynamic ensemble selection (2011) — dynamic selection
16. **X3** From clustering to clustering ensemble selection: A review (2021) — clustering
17. **X2** An enhanced selective ensemble deep learning method for rolling bearing fault diagnosis with beetle antennae search algorithm (2020)
18. **X2** A novel hierarchical selective ensemble classifier with bioinformatics application (2017)
19. **C3** Pruning in ordered bagging ensembles (2006)
20. **X1** Multi-method ensemble selection of spectral bands related to leaf biochemistry (2015)
21. **X4** Dynamic ensemble selection for multi-class imbalanced datasets (2018) — dynamic selection
22. **X1** Potential and Limitations of Ensemble Docking (2012)
23. **X3** Cluster Ensemble Selection (2008) — clustering
24. **C3** Getting the Most Out of Ensemble Selection (2006)
25. **X1** Selecting CMIP6 GCMs for CORDEX Dynamical Downscaling: Model Performance, Independence, and Climate Change Signals (2022)

### Q7: `"early phase of training" OR "critical learning periods" OR "early phase of neural network training" OR "early training dynamics"` (149 records; the 25 most cited)

1. **X1** Cognitive Strategies Dependent on the Hippocampus and Caudate Nucleus in Human Navigation: Variability and Change with Practice (2003)
2. **X1** Strength training effects in prepubescent boys (1990)
3. **X1** Effects of combined resistance and cardiovascular training on strength, power, muscle cross-sectional area, and endurance markers in middle-aged men (2004)
4. **C4** The Early Phase of Neural Network Training (2020)
5. **C4** The Break-Even Point on Optimization Trajectories of Deep Neural Networks (2020)
6. **X1** mTOR signaling response to resistance exercise is altered by chronic resistance training and detraining in skeletal muscle (2013)
7. **X1** Lack of human muscle architectural adaptation after short‐term strength training (2006)
8. **X1** Learning to play a melody: An fMRI study examining the formation of auditory-motor associations (2011)
9. **C4** Neural Networks as Kernel Learners: The Silent Alignment Effect (2022)
10. **X0** A Closer Look at Deep Learning Methods on Tabular Datasets (2024)
11. **C4** Critical Learning Periods in Deep Networks. (2018)
12. **X4** Learning from Failure: Training Debiased Classifier from Biased Classifier (2020) — debiasing
13. **D** Critical Learning Periods in Deep Neural Networks (2017) — arXiv version of Q7 record 11
14. **X1** Blood flow restricted training leads to myocellular macrophage infiltration and upregulation of heat shock proteins, but no apparent muscle damage (2017)
15. **X1** Operant Conditioning of Cardiac Function: A Status Report (1972)
16. **X1** Interprofessional education in anatomy: Learning together in medical and nursing training (2014)
17. **X4** Seizing Critical Learning Periods in Federated Learning (2022) — federated learning
18. **X1** Vocal Memory and Learning in Adult Bengalese Finches with Regenerated Hair Cells (2002)
19. **X1** The Role of Age-Specific Learning and Experience for Turtles Navigating a Changing Landscape (2015)
20. **X1** Real-Time Strategy Video Game Experience and Visual Perceptual Learning (2015)
21. **X4** CriticalFL: A Critical Learning Periods Augmented Client Selection Framework for Efficient Federated Learning (2023) — federated learning
22. **X4** DeFL: Defending against Model Poisoning Attacks in Federated Learning via Critical Learning Periods Awareness (2023) — federated learning
23. **X1** Epistemological beliefs and therapeutic health concepts of physiotherapy students and professionals (2014)
24. **X1** Developing Intuition: Neural Correlates of Cognitive-Skill Learning in Caudate Nucleus (2012)
25. **X1** Interset Stretching vs. Traditional Strength Training: Effects on Muscle Strength and Size in Untrained Individuals (2019)

### Forward snowballing: the 31 papers citing SPTD (Semantic Scholar)

1. **X2** Selective calibration of direct OCO-2 level-1B XCO2 retrieval across held-out TCCON stations (2026)
2. **X0** BARS: Budget-Aware Sequential Sampling with Refusal for Majority Identification under Unknown Distributions (2026) — sequential sampling
3. **X2** RiMS-FiLM: Non-Destructive Multimodal Screening for Fixed-Budget Re-Inspection Prioritization of Maize Kernels (2026)
4. **X3** A two-stage learning architecture for reliable financial time series forecasting (2026)
5. **X2** AquaSelect: Learning when to abstain via score fusion for reliable underwater species classification (2026)
6. **X2** Learning Selective Deferral Policies for Reliable Medical Text Classification (2026)
7. **X4** Secure Artificial Intelligence with Lightweight Post-Processing Defense against Adversarial Attacks (2026) — adversarial
8. **X6** CHASE: Competing Hypotheses for Ambiguity-Aware Selective Prediction (2026) — arXiv only
9. **X2** Conformal selective prediction with cost aware deferral for safe clinical triage under distribution shift (2026)
10. **X0** Suitability Filter: A Statistical Framework for Classifier Evaluation in Real-World Deployment Settings (2025) — evaluates a model on deployment data, not per input
11. **X4** Protecting against simultaneous data poisoning attacks (2024) — data poisoning
12. **C1** Confidence-aware Contrastive Learning for Selective Classification (2024)
13. **X3** To Believe or Not to Believe Your LLM (2024) — language models
14. **X0** Selective Explanations (2024) — explanations
15. **X3** Conformal Alignment: Knowing When to Trust Foundation Models with Guarantees (2024) — foundation models
16. **X4** Attacking Bayes: On the Adversarial Robustness of Bayesian Neural Networks (2024) — adversarial
17. **X3** Mitigating LLM Hallucinations via Conformal Abstention (2024) — language models
18. **X3** LTAU-FF: Loss Trajectory Analysis for Uncertainty in atomistic Force Fields (2024) — regression; uses the training trajectory
19. **X0** Function-Space Regularization in Neural Networks: A Probabilistic Perspective (2023)
20. **X0** Advancing Perception in Artificial Intelligence through Principles of Cognitive Science (2023)
21. **X4** Gradients Look Alike: Sensitivity is Often Overestimated in DP-SGD (2023) — privacy
22. **C1** Training Private Models That Know What They Don't Know (2023) — also uses checkpoints (C2)
23. **X0** Distilling BlackBox to Interpretable Models for Efficient Transfer Learning (2023)
24. **C1** ASPEST: Bridging the Gap Between Active Learning and Selective Prediction (2023) — ensembles of snapshots (C2)
25. **X4** Tackling Shortcut Learning in Deep Neural Networks: An Iterative Approach with Interpretable Models (2023) — spurious correlations
26. **X4** Beyond Distribution Shift: Spurious Features Through the Lens of Training Dynamics (2023) — spurious features
27. **D** Selective classification using a robust meta-learning approach (2022) — arXiv version of the ICLR 2024 paper below
28. **C2** Metadata Archaeology: Unearthing Data Subsets by Leveraging Training Dynamics (2022)
29. **X4** Tubes Among Us: Analog Attack on Automatic Speaker Identification (2022) — adversarial
30. **C1** Learning model uncertainty as variance-minimizing instance weights (2024)
31. **X6** Trusting the Untrustworthy: A Cautionary Tale on the Pitfalls of Training-based Rejection Option (2023) — no venue

### Backward snowballing: the 31 works SPTD reviews (section 2.1) or compares with (section 4.1)

1. **C1** Hendrycks & Gimpel: A baseline for detecting misclassified and out-of-distribution examples
2. **D** Geifman & El-Yaniv: Selective classification for deep neural networks — Q1
3. **X4** Guo et al.: On calibration of modern neural networks — calibration
4. **D** Geifman & El-Yaniv: SelectiveNet — Q1
5. **X1** Potra & Wright: Interior-point methods — optimization
6. **D** Liu et al.: Deep gamblers — Q1
7. **D** Huang et al.: Self-adaptive training — Q1
8. **D** Feng et al. (2021): Selective prediction-set models with coverage rate guarantees — Q2
9. **C1** Geifman, Uziel & El-Yaniv: Bias-reduced uncertainty estimation for deep neural classifiers — uses earlier snapshots (C2)
10. **D** Gangrade et al.: Selective classification via one-sided prediction — Q1
11. **X3** Khani et al.: Unanimous prediction for 100% precision — semantic parsing
12. **C1** Lakshminarayanan et al.: Deep ensembles
13. **X3** Zaoui et al.: Regression with reject option — regression
14. **C1** Gal & Ghahramani: Dropout as a Bayesian approximation
15. **X0** Srivastava et al.: Dropout — regularization
16. **X3** Alexandrov et al.: GluonTS — time series
17. **X0** Peng et al. (2023): CAME, contrastive automated model evaluation — estimates accuracy without labels
18. **X0** Peng et al. (2024): Energy-based automated model evaluation — estimates accuracy without labels
19. **D** Huang et al.: Snapshot ensembles — Q4
20. **D** Chen et al.: Checkpoint ensembles — Q4
21. **D** Swayamdipta et al.: Dataset cartography — Q5
22. **X4** Adila & Kang: Understanding out-of-distribution: a perspective of data dynamics — out-of-distribution
23. **X0** Jiang et al. (2020): Characterizing structural regularities of labeled data — many models trained on subsets
24. **C2** Toneva et al.: An empirical study of example forgetting
25. **X0** Baldock et al.: Deep learning through the lens of example difficulty — layer-wise probes, not checkpoints
26. **X4** Hooker et al.: What do compressed deep neural networks forget? — model compression
27. **X0** Feldman & Zhang: What neural networks memorize and why — many models trained on subsets
28. **C2** Agarwal et al.: Estimating example difficulty using variance of gradients
29. **X0** Jiang et al. (2021): Assessing generalization of SGD via disagreement — disagreement between runs predicts test error
30. **X0** Baek et al.: Agreement-on-the-line — performance under distribution shift
31. **C1** Feng et al. (2023): Towards better selective classification (baseline)

### Other sources: 5 works known to the authors

1. **C3** Zhou, Wu & Tang (2002): Ensembling neural networks: many could be better than all
2. **C3** Margineantu & Dietterich (1997): Pruning adaptive boosting
3. **C3** Kuncheva & Whitaker (2003): Measures of diversity in classifier ensembles
4. **C2** Fort, Hu & Lakshminarayanan (2019): Deep ensembles: a loss landscape perspective
5. **C2** Izmailov et al. (2018): Averaging weights leads to wider optima and better generalization
