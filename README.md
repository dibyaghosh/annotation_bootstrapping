# Visual Pre-Training on Unlabeled Images using Reinforcement Learning

Website: [https://dibyaghosh.com/annotation_bootstrapping](https://dibyaghosh.com/annotation_bootstrapping)
ArXiV: [https://arxiv.org/abs/2506.11967](https://arxiv.org/abs/2506.11967)
Code: [https://github.com/dibyaghosh/annotation_bootstrapping](https://github.com/dibyaghosh/annotation_bootstrapping)

This is a JAX-based codebase for pre-training vision models. It borrows significantly from other codebases, most notably [big_vision](https://github.com/google-research/big_vision). 

The primary logic for the annotation bootstrapping update can be found in the `lv3/ab` folder, specifically in the `lv3/ab/utils.py` file.