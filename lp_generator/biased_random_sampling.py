import numpy as np

import os
from ontolearn.refinement_operators import ExpressRefinement
from ontolearn.knowledge_base import KnowledgeBase
from owlapy.render import DLSyntaxObjectRenderer
from ontolearn.utils.static_funcs import concept_len
from .helper_funcs import sample_examples, generate_data_description, \
    generate_concepts_parallel
import json


class BiasedRandomLPGenerator:
    def __init__(self, knowledge_base, max_iterations=1000, sample_ind_size=100,
                 max_example_percent=0.1, seed=42, generate_data_description=True, save_path=None, beyond_alc=False,
                 max_child_length=10, max_length=10, refinement_expressivity=0.2, second_level_refinement=False,
                 num_sub_roots=50, max_data_len=500, max_data_parcent=None):
        self.kb = knowledge_base
        self.max_itter = max_iterations
        self.sample_ind_size = sample_ind_size
        self.dataset = dict()
        self.root = self.kb.generator.thing
        self.curr_itter = 0
        self.concept_dict = dict()
        self.concepts = None
        self.all_individuals = set(self.kb.individuals())
        self.all_individuals_str = set(i.str for i in self.all_individuals)

        self.refinement_operator = ExpressRefinement(knowledge_base=self.kb, max_child_length=max_child_length,
                                                         sample_fillers_count=5,
                                                         downsample=True, use_inverse=beyond_alc,
                                                         use_card_restrictions=beyond_alc,
                                                         use_numeric_datatypes=beyond_alc, use_time_datatypes=beyond_alc,
                                                         use_boolean_datatype=beyond_alc,
                                                         expressivity=refinement_expressivity)


        self.max_example_percent = max_example_percent
        self.seed = seed
        self.dl_syntax_renderer = DLSyntaxObjectRenderer()
        self.generate_data_description = generate_data_description
        self.save_path = save_path
        self.max_length = max_length
        self.max_data_len = max_data_len
        self.max_data_parcent = max_data_parcent / 100 if max_data_parcent is not None else None
        self.num_sub_roots = num_sub_roots
        self.second_level_refinement = second_level_refinement
        self.curr_data_len = 0

    def get_concepts(self):
        self.concept_dict, self.concepts = generate_concepts_parallel(self.kb, self.root, self.refinement_operator,
                                                                      self.max_example_percent, self.max_length,
                                                                      self.num_sub_roots, self.second_level_refinement)

    def generate_lps_biased_random(self, concept_dict=None, concepts=None, concept_len_dict = None):
        if concept_dict is not None and concepts is not None:
            self.concept_dict = concept_dict
            self.concepts = concepts
            self.concept_len_dict = concept_len_dict
        else:
            print("generating concepts using the refinement operator...")
            self.get_concepts()
            
        np.random.seed(self.seed)
        
        if self.max_data_parcent is not None:
            self.max_data_len = int(len(self.concepts) * self.max_data_parcent)
            print(f"Setting max_data_len to {self.max_data_len} based on max_data_parcent of {self.max_data_parcent}")
            
        # 1. Determine exactly how many concepts (N) to sample
        num_to_sample = min(self.max_data_len, len(self.concepts))
        
        # 2. Calculate a weight for every concept based on INVERSE Coverage
        weights = np.zeros(len(self.concepts))
        for i, lp in enumerate(self.concepts):
            # Coverage = number of positive individuals this concept captures
            coverage = len(self.concept_dict[lp])
            
            # REVERSE WEIGHTING: Smaller coverage yields a higher weight.
            # We use 1.0 / (coverage + 1.0) to avoid division by zero.
            weights[i] = 1.0 / (coverage + 1.0)
            
        # 3. Normalize weights into a probability distribution (must sum to 1.0)
        probabilities = weights / np.sum(weights)
        
        # 4. Select N concepts using the biased probabilities
        sampled_indices = np.random.choice(
            len(self.concepts), 
            size=num_to_sample, 
            replace=False, 
            p=probabilities
        )
        sampled_concepts = [self.concepts[i] for i in sampled_indices]
        
        # 5. Process the batched selection
        for lp in sampled_concepts:
            if type(self.concept_dict[lp][0]) == str:
                raw_pos_set = set(i for i in self.concept_dict[lp])
            else:
                raw_pos_set = set(i.str for i in self.concept_dict[lp])
                
            raw_neg_set = self.all_individuals_str - raw_pos_set
            raw_pos = list(raw_pos_set)
            raw_neg = list(raw_neg_set)
            
            pos, neg = sample_examples(raw_pos, raw_neg, self.sample_ind_size)
            pos = [ind.split("/")[-1] for ind in pos]
            neg = [ind.split("/")[-1] for ind in neg]
            
            if isinstance(lp, str):
                concept_name = lp
                concept_length = self.concept_len_dict[lp]
            else:
                concept_name = self.dl_syntax_renderer.render(lp.get_nnf())
                concept_length = concept_len(lp)
                
            self.dataset[concept_name] = {
                'positive examples': pos, 
                'negative examples': neg,
                'length': concept_length
            }
            
        self.curr_data_len = len(self.dataset)

        if self.generate_data_description:
            description = generate_data_description(self.dataset)
            print(description)
            
        if self.save_path is not None:
            dataset = list(self.dataset.items())
            os.makedirs(self.save_path, exist_ok=True)  # Creates dir and ignores if it exists
            save_path_lp = os.path.join(self.save_path, 'generated_lps.json')
            with open(save_path_lp, 'w', encoding="utf-8") as f:
                json.dump(dataset, f, indent=3, ensure_ascii=False)
    
    def generate_lps_random(self, concept_dict=None, concepts=None, concept_len_dict = None):
        if concept_dict is not None and concepts is not None:
            self.concept_dict = concept_dict
            self.concepts = concepts
            self.concept_len_dict = concept_len_dict
        else:
            print("generating concepts using the refinement operator...")
            self.get_concepts()
            
        np.random.seed(self.seed)
        
        if self.max_data_parcent is not None:
            self.max_data_len = int(len(self.concepts) * self.max_data_parcent)
            print(f"Setting max_data_len to {self.max_data_len} based on max_data_parcent of {self.max_data_parcent}")
            
        # 1. Determine exactly how many concepts (N) to sample
        num_to_sample = min(self.max_data_len, len(self.concepts))
        
        # 2. Select N concepts at once (without replacement)
        # We sample indices rather than objects directly to avoid numpy array flattening issues with custom classes
        sampled_indices = np.random.choice(len(self.concepts), size=num_to_sample, replace=False)
        sampled_concepts = [self.concepts[i] for i in sampled_indices]
        
        # 3. Process the batched selection
        for lp in sampled_concepts:
            if type(self.concept_dict[lp][0]) == str:
                raw_pos_set = set(i for i in self.concept_dict[lp])
            else:
                raw_pos_set = set(i.str for i in self.concept_dict[lp])
                
            raw_neg_set = self.all_individuals_str - raw_pos_set
            raw_pos = list(raw_pos_set)
            raw_neg = list(raw_neg_set)
            
            pos, neg = sample_examples(raw_pos, raw_neg, self.sample_ind_size)
            pos = [ind.split("/")[-1] for ind in pos]
            neg = [ind.split("/")[-1] for ind in neg]
            
            if isinstance(lp, str):
                concept_name = lp
                concept_length = self.concept_len_dict[lp]
            else:
                concept_name = self.dl_syntax_renderer.render(lp.get_nnf())
                concept_length = concept_len(lp)
                
            self.dataset[concept_name] = {
                'positive examples': pos, 
                'negative examples': neg,
                'length': concept_length
            }
            
        self.curr_data_len = len(self.dataset)

        if self.generate_data_description:
            description = generate_data_description(self.dataset)
            print(description)
            
        if self.save_path is not None:
            dataset = list(self.dataset.items())
            os.makedirs(self.save_path, exist_ok=True)  # Creates dir and ignores if it exists
            save_path_lp = os.path.join(self.save_path, 'generated_lps.json')
            with open(save_path_lp, 'w', encoding="utf-8") as f:
                json.dump(dataset, f, indent=3, ensure_ascii=False)
    def generate_lps(self, concept_dict=None, concepts=None, concept_len_dict = None):
        if concept_dict is not None and concepts is not None:
            self.concept_dict = concept_dict
            self.concepts = concepts
            self.concept_len_dict = concept_len_dict
        else:
            print("generating concepts using the refinement operator...")
            self.get_concepts()
        np.random.seed(self.seed)
        
        if self.max_data_parcent is not None:
            self.max_data_len = int(len(self.concepts) * self.max_data_parcent)
            print(f"Setting max_data_len to {self.max_data_len} based on max_data_parcent of {self.max_data_parcent}")
            
        while self.curr_itter < self.max_itter and len(self.concepts) > 0:
            # take a random float r in [0, 1]
            lp = np.random.choice(self.concepts)
            r = np.random.rand()  # faster than random.random() because it is implemented in C
            # and optimized for performance.
            if r > 0.5:
                self.concepts.remove(lp)
                if type(self.concept_dict[lp][0]) == str:
                    raw_pos_set = set(i for i in self.concept_dict[lp])
                else:
                    raw_pos_set = set(i.str for i in self.concept_dict[lp])
                # raw_pos_set = set(i.str for i in self.concept_dict[lp])
                raw_neg_set = self.all_individuals_str - raw_pos_set
                raw_pos = list(raw_pos_set)
                raw_neg = list(raw_neg_set)
                pos, neg = sample_examples(raw_pos, raw_neg, self.sample_ind_size)
                pos = [ind.split("/")[-1] for ind in pos]
                neg = [ind.split("/")[-1] for ind in neg]
                if isinstance(lp, str):
                    concept_name = lp
                    concept_length = concept_len_dict[lp]
                else:
                    concept_name = self.dl_syntax_renderer.render(lp.get_nnf())
                    concept_length = concept_len(lp)
                # concept_name = self.dl_syntax_renderer.render(lp.get_nnf())
                self.dataset[concept_name] = {'positive examples': pos, 'negative examples': neg,
                                              'length': concept_length}
                self.curr_data_len = len(self.dataset)
                if self.curr_data_len >= self.max_data_len:
                    print(f"Reached maximum data length of {self.max_data_len}. Stopping generation.")
                    break

            self.curr_itter += 1
        if self.generate_data_description:
            description = generate_data_description(self.dataset)
            print(description)
        if self.save_path is not None:
            dataset = list(self.dataset.items())

            os.makedirs(self.save_path, exist_ok=True)  # Creates dir and ignores if it exists

            save_path_lp = os.path.join(self.save_path, 'generated_lps.json')

            with open(save_path_lp, 'w', encoding="utf-8") as f:
                json.dump(dataset, f, indent=3, ensure_ascii=False)
                