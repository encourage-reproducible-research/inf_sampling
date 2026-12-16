"""
MMS_Inf: python generate_learning_problems.py --beyond_alc False --second_level_refinement True --num_sub_roots 25 --sampling_strategy informative --epsilon 0.001 --sample_ind_size 50 --max_example_percent 0.25 --exemplar_sampling True --temperature 0.001 --similarity_type max --max_data_parcent 50 --path_kb datasets/family/kb/ontology.owl --path_embeddings datasets/family/embeddings/DeCaL_entity_embeddings.csv --save_path datasets/family/train_data/informative/max_sim_50 --concept_dict_path datasets/family/train_data/concepts/family/lp_gen_concept_dict.json --concepts_path datasets/family/train_data/concepts/family/lp_gen_concepts.json --concept_len_dict_path datasets/family/train_data/concepts/family/concept_len_dict.json --max_iter 50000 --seed 546 --generate_data_description True --get_emb_short_name True --generate_and_save_concept_pool False
"""

import argparse
import random
import numpy as np
import pandas as pd
import time
import json
import os

from ontolearn.knowledge_base import KnowledgeBase
from lp_generator.biased_random_sampling import BiasedRandomLPGenerator
from lp_generator.infomativity_sampling import InformativityBasedLPGenerator
from lp_generator.helper_funcs import get_short_name
from ontolearn.utils.static_funcs import concept_len


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def str2bool(v):
    if isinstance(v, bool):
        return v
    elif v.lower() in ['t', 'true', 'y', 'yes', '1']:
        return True
    elif v.lower() in ['f', 'false', 'n', 'no', '0']:
        return False
    else:
        raise ValueError('Invalid boolean value.')


def start(args):
    # 1. Load Knowledge Base
    print(f"Loading Knowledge Base from: {args.path_kb}")
    kb = KnowledgeBase(path=args.path_kb)

    # 2. Load Embeddings (Expects a CSV/Parquet where index is individual name)
    print(f"Loading Embeddings from: {args.path_embeddings}")
    if args.path_embeddings.endswith('.csv'):
        embeddings = pd.read_csv(args.path_embeddings, index_col=0).drop_duplicates(subset="0")
    else:
        raise ValueError("Embeddings file must be .csv")

    if args.get_emb_short_name:
        embeddings.index = embeddings.index.map(get_short_name)

    kmeans_strategies = {'ssp', 'typiclust', 'stratified'}

    # 3. Initialize Generator
    if args.sampling_strategy == 'informative' or args.sampling_strategy in kmeans_strategies:
        print(f"Using InformativityBasedLPGenerator (strategy: {args.sampling_strategy})")
        lp_gen = InformativityBasedLPGenerator(
            knowledge_base=kb,
            embeddings=embeddings,
            sample_ind_size=args.sample_ind_size,
            max_example_percent=args.max_example_percent,
            seed=args.seed,
            second_level_refinement=args.second_level_refinement,
            save_path=args.save_path,
            beyond_alc=args.beyond_alc,
            max_child_length=args.max_child_length,
            max_length=args.max_length,
            refinement_expressivity=args.refinement_expressivity,
            generate_data_description=args.generate_data_description,
            num_sub_roots=args.num_sub_roots,
            epsilon=args.epsilon,
            max_data_len=args.max_data_len,
            max_data_parcent=args.max_data_parcent,
            max_itter=args.max_iter,
            similarity_type=args.similarity_type,
            temperature=args.temperature,
            clip_zero=args.clip_zero
        )
    elif args.sampling_strategy == 'random':
        print("Using Biased Random Sampling Generator")
        lp_gen = BiasedRandomLPGenerator(
            knowledge_base=kb,
            sample_ind_size=args.sample_ind_size,
            max_example_percent=args.max_example_percent,
            seed=args.seed,
            generate_data_description=args.generate_data_description,
            save_path=args.save_path,
            beyond_alc=args.beyond_alc,
            max_child_length=args.max_child_length,
            max_length=args.max_length,
            refinement_expressivity=args.refinement_expressivity,
            second_level_refinement=args.second_level_refinement,
            num_sub_roots=args.num_sub_roots,
            max_data_len=args.max_data_len,
            max_iterations=args.max_iter,
            max_data_parcent=args.max_data_parcent
        )

    if args.generate_and_save_concept_pool:
        lp_gen.get_concepts()
        new_concept_dict = {}
        new_concepts = []
        concept_len_dict = {}
        for key, value in lp_gen.concept_dict.items():
            serialized_key = lp_gen.dl_syntax_renderer.render(key.get_nnf())
            serialized_value = [ind.str for ind in value]
            new_concept_dict[serialized_key] = serialized_value
            new_concepts.append(serialized_key)
            concept_len_dict[serialized_key] = concept_len(key)
            # if concept_len(key) == 1 then we remove it from everywhere else
            if concept_len(key) == 1:
                new_concept_dict.pop(serialized_key, None)
                new_concepts.remove(serialized_key)
                concept_len_dict.pop(serialized_key, None)

        # save the new concept dict, new concepts list, and concept len dict to json files
        os.makedirs(os.path.dirname(args.concept_dict_path), exist_ok=True)
        os.makedirs(os.path.dirname(args.concepts_path), exist_ok=True)
        os.makedirs(os.path.dirname(args.concept_len_dict_path), exist_ok=True)
        with open(args.concept_dict_path, 'w') as f:
            json.dump(new_concept_dict, f, indent=4)
        with open(args.concepts_path, 'w') as f:
            json.dump(new_concepts, f, indent=4)
        with open(args.concept_len_dict_path, 'w') as f:
            json.dump(concept_len_dict, f, indent=4)

    # 4. Generate Learning Problems based on the specified sampling strategy
    strat_time = time.time()
    if args.concept_dict_path and args.concepts_path and args.concept_len_dict_path:
        with open(args.concept_dict_path, 'r') as f:
            concept_dict = json.load(f)
        with open(args.concepts_path, 'r') as f:
            concepts = json.load(f)
        with open(args.concept_len_dict_path, 'r') as f:
            concept_len_dict = json.load(f)

        if args.sampling_strategy == 'informative':
            lp_gen.generate_lps(
                exemplar_sampling=args.exemplar_sampling,
                concept_dict=concept_dict,
                concepts=concepts,
                concept_len_dict=concept_len_dict
            )
        elif args.sampling_strategy in kmeans_strategies:
            lp_gen.generate_lps_kmeans_baseline(
                selection_mode=args.sampling_strategy,
                exemplar_sampling=args.exemplar_sampling,
                num_clusters=args.num_clusters,
                max_clusters=args.max_clusters,
                knn_k=args.knn_k,
                concept_dict=concept_dict,
                concepts=concepts,
                concept_len_dict=concept_len_dict
            )
        elif args.sampling_strategy == 'random':
            lp_gen.generate_lps(
                concept_dict=concept_dict,
                concepts=concepts,
                concept_len_dict=concept_len_dict
            )
    else:
        if args.sampling_strategy == 'informative':
            lp_gen.generate_lps(exemplar_sampling=args.exemplar_sampling)
        elif args.sampling_strategy in kmeans_strategies:
            lp_gen.generate_lps_kmeans_baseline(
                selection_mode=args.sampling_strategy,
                exemplar_sampling=args.exemplar_sampling,
                num_clusters=args.num_clusters,
                max_clusters=args.max_clusters,
                knn_k=args.knn_k
            )
        elif args.sampling_strategy == 'random':
            lp_gen.generate_lps()

    time_taken = time.time() - strat_time
    print(f"Time taken for generation: {time_taken:.2f} seconds")
    print(f"Generation complete. Results saved to: {args.save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Informativity-based LP Generator')

    # Logic & Refinement Hyperparameters
    parser.add_argument('--beyond_alc', type=str2bool, default=False,
                        help='Use complex constructs (inverse, card, etc.)')
    parser.add_argument('--max_child_length', type=int, default=10)
    parser.add_argument('--max_length', type=int, default=10)
    parser.add_argument('--refinement_expressivity', type=float, default=0.2)
    parser.add_argument('--second_level_refinement', type=str2bool, default=False,
                        help='Whether to perform second level refinement to generate more data')
    parser.add_argument('--num_sub_roots', type=int, default=50)

    # Sampling & Informativity Hyperparameters
    parser.add_argument('--sampling_strategy', type=str, default='informative',
                        choices=['random', 'informative', 'ssp', 'typiclust', 'stratified'],
                        help='Type of sampling to be used (random, informative, ssp, typiclust, stratified)')
    parser.add_argument('--epsilon', type=float, default=0.01, help='Small constant for informativity calculation')
    parser.add_argument('--sample_ind_size', type=int, default=100, help='Number of examples to sample')
    parser.add_argument('--max_example_percent', type=float, default=0.1)
    parser.add_argument('--exemplar_sampling', type=str2bool, default=False,
                        help='Whether to use exemplar sampling for informative data generation')
    parser.add_argument('--temperature', type=float, default=0.01, help='Temperature for sampling (if applicable)')
    parser.add_argument('--similarity_type', type=str, default='mean',
                        help='Type of similarity to use for informativity (mean, max)')
    parser.add_argument('--clip_zero', type=str2bool, default=True,
                        help='Clip negative similarities at zero (True: Inf, False: unclipped Inf_lin)')
    parser.add_argument('--max_data_len', type=int, default=1000, help='Max number of LPs to generate')
    parser.add_argument('--max_data_parcent', type=float, default=None, help='Max percentage of LPs to generate')

    # K-Means Baseline Hyperparameters
    parser.add_argument('--num_clusters', type=int, default=None,
                        help='Number of K-Means clusters (auto-computed if None)')
    parser.add_argument('--max_clusters', type=int, default=100,
                        help='Maximum number of K-Means clusters when num_clusters is None')
    parser.add_argument('--knn_k', type=int, default=20,
                        help='Number of nearest neighbors for TypiClust typicality scoring')

    # Paths
    parser.add_argument('--path_kb', type=str, required=True, help='Path to OWL ontology')
    parser.add_argument('--path_embeddings', type=str, required=True, help='Path to embeddings CSV')
    parser.add_argument('--save_path', type=str, default='./results', help='Directory to save JSON results')
    parser.add_argument('--concept_dict_path', type=str, default=None,
                        help='Path to predefined concept dict (JSON) for sampling')
    parser.add_argument('--concepts_path', type=str, default=None,
                        help='Path to predefined concepts (JSON) for sampling')
    parser.add_argument('--concept_len_dict_path', type=str, default=None,
                        help='Path to predefined concept length dict (JSON) for sampling')

    # Others
    parser.add_argument('--max_iter', type=int, default=400, help='Max iterations to attempt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--generate_data_description', type=str2bool, default=False,
                        help='Whether to generate data description')
    parser.add_argument('--get_emb_short_name', type=str2bool, default=False,
                        help='Whether to perform emb shortname mapping')
    parser.add_argument('--generate_and_save_concept_pool', type=str2bool, default=False,
                        help='Whether to generate and save a pool of concepts used during sampling')

    args = parser.parse_args()
    set_seed(args.seed)

    start(args)
