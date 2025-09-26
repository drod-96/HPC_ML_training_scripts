import os
import pickle as pkl
from src.dhnv2 import *
from src.helpers import *
import pandas as pd

results = []

for dhn_id in [1,2,3,4,100,101,102,103,104,105,106,108,109,110,111,112,122,133,137]:
    
    print(f'Treating dhn {dhn_id}')
    # we start by reading the DHN from pickles
    file_pkl = os.path.join('pickled_dhns', f'dhn{dhn_id}.pkl')
    dhn = None
    if os.path.exists(file_pkl):
        with open(file_pkl, 'rb') as file:
            dhn = pkl.load(file)
            
    total_loss_all_pipes, total_consumption = get_dhn_total_e_loss_new(dhn, dhn_id, on_only_test_set=False)
    total_e_produced = total_loss_all_pipes + total_consumption
    total_pipes_length = dhn.edge_features_v2['length'].sum()
    results.append({
      'dhn_id': dhn_id,
      'total_loss': total_loss_all_pipes, # no converted
      'total_consumption': total_consumption,
      'total_production': total_e_produced,
      'ratio_e_loss_production': total_loss_all_pipes / total_e_produced,
      'ratio_e_loss_consumption': total_loss_all_pipes / total_consumption,
      'linear_heat_density_wh_per_m': (total_consumption * 60 / 3600) / total_pipes_length,
      'linear_heat_density_wh_per_m_per_year': 2*(total_consumption * 60 / 3600) / total_pipes_length / (365*24),
    })
    
pd.DataFrame.from_records(results).to_csv('DHNs_total_thermal_losses_new.csv')