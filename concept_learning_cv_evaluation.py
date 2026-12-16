"""
NCES: python concept_learning_cv_evaluation.py --kb datasets/family/kb/ontology.owl --lps datasets/family/test_data/lps.json --learner_types nces --path_of_nces_embeddings datasets/family/embeddings/DeCaL_entity_embeddings.csv --path_of_nces_trained_models trained_models/nces/random/50/family/trained_models --num_predictions 10 --report results/informative/max_sim_50/family/family_results_nces.csv

ROCES: python concept_learning_cv_evaluation.py --kb datasets/family/kb/ontology.owl --lps datasets/family/test_data/lps.json --learner_types roces --path_of_roces_trained_models trained_models/roces/random/50/family/trained_models --num_predictions 10 --report results/informative/max_sim_50/family/family_results_roces.csv
"""

import json
import time
import os
from typing import Union
import pandas as pd
from ontolearn.knowledge_base import KnowledgeBase
from learners import NCES, ROCES
from ontolearn.learning_problem import PosNegLPStandard
from ontolearn.metrics import F1
from owlapy.owl_individual import OWLNamedIndividual, IRI
import argparse
from ontolearn.utils.static_funcs import compute_f1_score

pd.set_option("display.precision", 5)


def parse_boolean_arg(arg_value: Union[str, bool]) -> bool:
    """
    Convert a string or boolean input into a proper boolean value.
    """
    if isinstance(arg_value, bool):
        return arg_value
    if isinstance(arg_value, str):
        lowered = arg_value.lower()
        if lowered in ('yes', 'true', '1'):
            return True
        elif lowered in ('no', 'false', '0'):
            return False
    raise ValueError('Boolean value expected (true/false).')


def dl_concept_learning(args):
    args.kb = os.path.abspath(args.kb)

    with open(args.lps) as json_file:
        settings = json.load(json_file)
    kb = KnowledgeBase(path=args.kb)

    # Initialize Learners
    if not args.learner_types or 'nces' in args.learner_types:
        nces = NCES(knowledge_base=kb, quality_func=F1(), load_pretrained=True,
                    path_of_embeddings=args.path_of_nces_embeddings,
                    path_of_trained_models=args.path_of_nces_trained_models,
                    learner_names=["LSTM", "GRU", "SetTransformer"],
                    num_predictions=args.num_predictions, verbose=0, enforce_validity=args.enforce_validity)

    if not args.learner_types or 'roces' in args.learner_types:
        roces = ROCES(knowledge_base=args.kb, k=50, quality_func=F1(), load_pretrained=True,
                      path_of_trained_models=args.path_of_roces_trained_models,
                      num_predictions=args.num_predictions, verbose=0, enforce_validity=args.enforce_validity)


    # dictionary to store the data
    data = dict()
    if "problems" in settings:
        problems = settings['problems'].items()
        positives_key = "positive_examples"
        negatives_key = "negative_examples"
    else:
        problems = settings.items()
        positives_key = "positive examples"
        negatives_key = "negative examples"

    for str_target_concept, examples in problems:
        error_file = open("errors.txt", "a")
        print('\nTarget concept: ', str_target_concept)

        # Load all positive and negative examples
        p = examples[positives_key]
        n = examples[negatives_key]

        data.setdefault("LP", []).append(str_target_concept)

        # Create a single learning problem using all data
        lp = PosNegLPStandard(pos={OWLNamedIndividual(i) for i in p},
                              neg={OWLNamedIndividual(i) for i in n})

        if not args.learner_types or 'nces' in args.learner_types:
            start_time = time.time()
            pred_nces = nces.fit(lp).best_hypotheses(n=1)
            print("NCES ends..", end="\t")
            rt_nces = time.time() - start_time

            f1_nces = compute_f1_score(individuals=frozenset({i for i in kb.individuals(pred_nces)}),
                                       pos=lp.pos, neg=lp.neg)

            data.setdefault("F1-NCES", []).append(f1_nces)
            data.setdefault("RT-NCES", []).append(rt_nces)
            print(f"NCES Quality: {f1_nces:.3f}", end="\t")
            print(f"NCES Runtime: {rt_nces:.3f}")

        if not args.learner_types or 'roces' in args.learner_types:
            start_time = time.time()
            try:
                pred_roces = roces.fit(lp).best_hypotheses(n=1)
                print("ROCES ends..", end="\t")
                rt_roces = time.time() - start_time

                f1_roces = compute_f1_score(individuals=frozenset({i for i in kb.individuals(pred_roces)}),
                                            pos=lp.pos, neg=lp.neg)

                data.setdefault("F1-ROCES", []).append(f1_roces)
                data.setdefault("RT-ROCES", []).append(rt_roces)
                print(f"ROCES Quality: {f1_roces:.3f}", end="\t")
                print(f"ROCES Runtime: {rt_roces:.3f}")
            except Exception as e:
                error_file.write(f"{str_target_concept}\n")
                print(f"\nAn error occurred: {e}")


    df = pd.DataFrame.from_dict(data)
    df.to_csv(args.report, index=False)
    print("\n--- Final Results ---")
    print(df)
    print("\n--- Averages ---")
    print(df.select_dtypes(include="number").mean())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Description Logic Concept Learning')
    parser.add_argument("--num_predictions", type = int, default = 500, help="no. of examples to use")
    parser.add_argument("--lps", type=str, required=True, help="Path to the learning problems")
    parser.add_argument("--kb", type=str, required=True, help="Knowledge base")
    parser.add_argument("--learner_types", type=str, nargs='*', default=None,
                        choices=["nces", "roces"],
                        help="List of available concept learning models")
    parser.add_argument("--path_of_nces_embeddings", type=str, default=None)
    parser.add_argument("--path_of_nces_trained_models", type=str, default=None)
    parser.add_argument("--path_of_roces_trained_models", type=str, default=None)
    parser.add_argument("--report", type=str, default="report.csv")
    parser.add_argument("--random_seed", type=int, default=1)
    parser.add_argument("--enforce_validity", type=parse_boolean_arg, default=None,
                        help="Use true/false to enable enforcement. If passed without value, defaults to True.")
    dl_concept_learning(parser.parse_args())