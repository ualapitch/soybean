#!/usr/bin/env python
"""Loader for the compressed genotype files of this assignment.

    from load_data import load_genotypes
    dosage, sample_id, snps = load_genotypes("data/sorghum_genotypes.npz")

dosage   float32 array [n_samples x n_snps]: number of alternate alleles (0, 1, 2)
sample_id  array of str: accession names, in the row order of dosage
snps     DataFrame: snp_id, chrom, pos, ref, alt for every column of dosage
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
MISSING = 255


def data_path(name):
    return os.path.join(DATA, name)


def load_genotypes(name):
    path = data_path(name) if not os.path.isabs(name) else name
    with np.load(path, allow_pickle=False) as z:
        dosage = z['dosage'].astype(np.float32)
        snps = pd.DataFrame({'snp_id': z['snp_id'], 'chrom': z['chrom'], 'pos': z['pos'],
                             'ref': z['ref'], 'alt': z['alt']})
        return dosage, z['sample_id'].astype(str), snps
