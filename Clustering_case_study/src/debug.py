import pandas as pd
import pickle as pkl
from src.dhnv2 import *
import os 

def get_dhn(dhn_id):
    path_ = os.path.join('pickled_dhns', f'dhn{dhn_id}.pkl')
    with open(path_, 'rb') as file:
        dhn = pkl.load(file)
        
    return dhn