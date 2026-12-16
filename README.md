# Semantic Informativeness Sampling for Data-Efficient Concept Learning

This repository contains the code for generating Description Logic (DL) learning problems using Informative, Random, and SSP
sampling strategies along with training and evaluating on neural concept learners **NCES** and **ROCES**.

## Datasets

Ensure your data directories are structured correctly (e.g., `datasets/family/kb/`, `datasets/family/embeddings/`, etc.) before running the commands below.

---

## Installation

> **Note:** The environment is currently suitable only for **Linux**.

Run the following command to create the environment, activate it, and install the necessary dependencies:

```bash
conda create -n inf_sampling python==3.11.15 --y && conda activate inf_sampling && pip install -e .

```

---

## Usage Examples

### Data Generation

Generate the learning problems (LPs) by sampling from the knowledge base. You can choose between random sampling or informative sampling strategies.

**Random Sampling**

```bash
python generate_learning_problems.py --beyond_alc False --second_level_refinement True --num_sub_roots 25 --sampling_strategy random --epsilon 0.001 --sample_ind_size 50 --max_example_percent 0.25 --exemplar_sampling True --temperature 0.001 --max_data_parcent 50 --path_kb datasets/family/kb/ontology.owl --path_embeddings datasets/family/embeddings/DeCaL_entity_embeddings.csv --save_path datasets/family/train_data/random/50/family --concept_dict_path datasets/family/train_data/concepts/family/lp_gen_concept_dict.json --concepts_path datasets/family/train_data/concepts/family/lp_gen_concepts.json --concept_len_dict_path datasets/family/train_data/concepts/family/concept_len_dict.json --max_iter 50000 --seed 42 --generate_data_description True --get_emb_short_name True --generate_and_save_concept_pool False

```

**Informative Sampling (Pairwise Mean Similarity)**

```bash
python generate_learning_problems.py --beyond_alc False --second_level_refinement True --num_sub_roots 25 --sampling_strategy informative --epsilon 0.001 --sample_ind_size 50 --max_example_percent 0.25 --exemplar_sampling True --temperature 0.001 --similarity_type mean --max_data_parcent 50 --path_kb datasets/family/kb/ontology.owl --path_embeddings datasets/family/embeddings/DeCaL_entity_embeddings.csv --save_path datasets/family/train_data/informative/mean_sim_50/family --concept_dict_path datasets/family/train_data/concepts/family/lp_gen_concept_dict.json --concepts_path datasets/family/train_data/concepts/family/lp_gen_concepts.json --concept_len_dict_path datasets/family/train_data/concepts/family/concept_len_dict.json --max_iter 50000 --seed 42 --generate_data_description True --get_emb_short_name True --generate_and_save_concept_pool False

```

**Informative Sampling (Mean-Max Similarity)**

```bash
python generate_learning_problems.py --beyond_alc False --second_level_refinement True --num_sub_roots 25 --sampling_strategy informative --epsilon 0.001 --sample_ind_size 50 --max_example_percent 0.25 --exemplar_sampling True --temperature 0.001 --similarity_type max --max_data_parcent 50 --path_kb datasets/family/kb/ontology.owl --path_embeddings datasets/family/embeddings/DeCaL_entity_embeddings.csv --save_path datasets/family/train_data/informative/max_sim_50/family --concept_dict_path datasets/family/train_data/concepts/family/lp_gen_concept_dict.json --concepts_path datasets/family/train_data/concepts/family/lp_gen_concepts.json --concept_len_dict_path datasets/family/train_data/concepts/family/concept_len_dict.json --max_iter 50000 --seed 42 --generate_data_description True --get_emb_short_name True --generate_and_save_concept_pool False

```

### Training

Train the neural concept learners on the generated datasets.

**NCES Model**

```bash
python train_nces.py --kb datasets/family/kb/ontology.owl --synthesizer NCES --num_predictions 10 --path_train_data datasets/family/train_data/random/50/family/generated_lps.json --storage_path trained_models/nces/random/50/family --path_temp_embeddings datasets/family/embeddings --epochs 300

```

**ROCES Model**

```bash
python train_nces.py --kb datasets/family/kb/ontology.owl --synthesizer ROCES --roces_k 10 --path_train_data datasets/family/train_data/random/50/family/generated_lps.json --storage_path trained_models/roces/random/50/family --path_temp_embeddings datasets/family/embeddings --epochs 300

```

### Evaluation

Evaluate the trained models using the cross-validation evaluation script. The metrics will be saved to the specified `.csv` report files.

**NCES Evaluation**

```bash
python concept_learning_cv_evaluation.py --kb datasets/family/kb/ontology.owl --lps datasets/family/test_data/lps.json --learner_types nces --path_of_nces_embeddings datasets/family/embeddings/DeCaL_entity_embeddings.csv --path_of_nces_trained_models trained_models/nces/random/50/family/trained_models --num_predictions 10 --report results/informative/max_sim_50/family/family_results_nces.csv

```

**ROCES Evaluation**

```bash
python concept_learning_cv_evaluation.py --kb datasets/family/kb/ontology.owl --lps datasets/family/test_data/lps.json --learner_types roces --path_of_roces_trained_models trained_models/roces/random/50/family/trained_models --num_predictions 10 --report results/informative/max_sim_50/family/family_results_roces.csv

```
