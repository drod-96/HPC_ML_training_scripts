from src.constants import *

import pandas as pd
import os
import numpy as np

from warnings import simplefilter
simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

import matplotlib.pyplot as plt
import mat73 as mat

import networkx as nx

#region DHN from Excel V3
class DistrictHeatingNetworkIDIAP(object):
    """District heating network graph formulation which contains all important information from excel file
    """

    def __init__(self,
                 topology_file_path: str, 
                 dataset_file_path: str,
                 last_limit_simulation = 60, # Ne pas rendre les dernieres valeurs car tend vers 0 à cause de l'arret de la simu
                 transient_delay_in_time_step = 0,  # La durée de la partie transitoire au debut
                 ):
        
        self.topology_file_path = topology_file_path
        self.dataset_file_path = dataset_file_path
        
        self.undirected = True
        self.last_limit_simulation = last_limit_simulation

        self.adjacency_matrix = []
        self.edges_nodes = {} # List edges containing start and end nodes, list of edges, useful also for GNN
        self.nodes_coordinates = {} # Geographical positions of the nodes
        self.include_coord = True # Whether to include the coordinates
        self.nodes_colors = []
        self.producer_nodes = []
        self.transient_delay = transient_delay_in_time_step

        self.edge_labels = {} # Useful only for the draw
        self.node_labels = {} # Node labels dict with numbers
        self.edge_features = {} # Features qu'on va ou non utiliser mais je prefere les avoir toutes en un seul endroit (n'oubliez pas d'inclure ici les inversion de flux)
        self.edge_features_v2 = {} # Better than previous one to regroup useful information
        
        self._generate_adjacency_matrix_and_nodes_attributes()

        self.inverted_edges_indices = [] # in python indices
    
        # Puis les inputs
        self.dict_physical_values = self.generate_input_dictionnary()
        
        self.edge_labels = dict(zip(self.edges_nodes.values(), self.edges_nodes.keys())) # usefull for clustering
        
    def get_all_edges_with_inversion_fluxes(self, verbose=1):
        mw = self.dict_physical_values['mw']
        list_ = []
        for e, _ in self.edge_features_v2.iterrows():
            if self._any_flow_inversion_on_the_edge(mw[e,:]):
                list_.append(e)
        
        if verbose == 1:   
            print('Index of the edges with possible flux inversion: ', list_)
        return list_
        
    def get_inverted_edges_in_julia_indices(self):
        return [i+1 for i in self.inverted_edges_indices]

    def compute_edges_power(self, ms, ts_in, ts_out, tr_in, tr_out):
        p_in = ms * CP * (ts_in - tr_out)
        p_out = ms * CP * (ts_out - tr_in)
        p_loss = p_in - p_out
        return p_in, p_out, p_loss
        
    def _generate_adjacency_matrix_and_nodes_attributes(self):
        """Generates the adjacency matrix in the shape of (N x N) where adj[i, j] = np.array([tau/tau_p])

        Returns:
            tuple: adj or adj, coordinates, edges list or adj, edges list or adj, coordinates
        """

        nodes_df = pd.read_excel(self.topology_file_path, sheet_name=['nodes'])['nodes']
        pipes_df = pd.read_excel(self.topology_file_path, sheet_name=['pipes'])['pipes']

        n = len(nodes_df)
        
        adj_matrix = np.zeros(shape=(n, n), dtype=float)
        edge_index = 0
        
        for edge_index, row in pipes_df.iterrows():
            start_node_index = int(row['start node']) -1
            end_node_index = int(row['end node'])-1
            self.edges_nodes[edge_index] = (start_node_index, end_node_index)


        self.substations_nodes = []
        self.producer_nodes = []
        self.junction_nodes = []
        
        pipes_df.drop(pipes_df.columns[0], axis=1)
        self.edge_features = pipes_df
        
        is_substation_key = 'Is substation'
        for node_index, row in nodes_df.iterrows():
            
            x = row['x']
            y = row['y']
            is_substation = row[is_substation_key]
            self.nodes_coordinates[node_index] = np.array([x, y], dtype=float)
            
            if is_substation == 1:
                self.producer_nodes.append((int(node_index)+1))
            elif is_substation == -1:
                self.substations_nodes.append((int(node_index)+1))
            else:
                self.junction_nodes.append((int(node_index)+1))
            
        self.adjacency_matrix = adj_matrix
        
    def _any_flow_inversion_on_the_edge(self, mws):
        """Detects the edges where the sign of the MWs changes from positive to negative or vice versa.

        Args:
            mws (np.array): the mass flow rates

        Returns:
            bool: whether there is an inversion
        """
        signs = np.sign(mws[:-1]) * np.sign(mws[1:])  #  calculates the element-wise product of signs between adjacent elements. A negative product indicates a sign change (one positive and one negative).
        nt_inv = np.where(signs == -1)[0]
        return nt_inv.size > 2 # avoid anomalies of just one jump (TODO DR: see what causes that phenomenon on the julia physical simulation)
            
    def generate_input_dictionnary(self):
        """Generates the input dictionnary
            
            Some of the edges have been arbitrary chosen to be in opposite so we have "full" negative flow rate, 
            we must change this orientation by multipliying by - 1 the mass rate

        Args:
            matlab_file (str): the matlab file containing the data from physical simulations
            inverse_edges (list, optional): the inverse edges by default in the district heating of study. Defaults to [1, 2, 17].

        Returns:
            dict: the dictionnary containing the values
        """
        mat_file = self.dataset_file_path
        cut = self.transient_delay
        limit = self.last_limit_simulation
        
        matlab_variables = mat.loadmat(mat_file, use_attrdict=True)
        
        # Demands loads 
        loads = 0.0
        forecast_demands = 0.0
        if 'load' in matlab_variables:
            loads = matlab_variables['load'][:,cut:-limit]
            forecast_demands = matlab_variables['load'][:,cut:-limit]
        elif 'topology_load' in matlab_variables:
            loads = matlab_variables['topology_load'][:,cut:-limit]
            forecast_demands = matlab_variables['topology_load'][:,cut:-limit]
        
        if 'real_Pc' in matlab_variables:
            consumptions = matlab_variables['real_Pc'][:,cut:-limit]
            # if loads == 0.0:
            #     loads = matlab_variables['real_Pc'][:,cut:-limit]
            #     forecast_demands = matlab_variables['real_Pc'][:,cut:-limit]

        # Supply temperature at the center of each node (combination from all suppliers) = temperature supplied to next nodes
        nodes_supply_temperature_dynamic = matlab_variables['ts'][:,cut:-limit]
        # Return temperature at the center of each node (combination from all returners) = temperature returned to previous nodes
        nodes_return_temperature_dynamic = matlab_variables['tr'][:,cut:-limit]
        
        # Temperatures at the exit of the pipes
        pipes_tsin = matlab_variables['tsin'][:,cut:-limit]
        pipes_tsout = matlab_variables['tsout'][:,cut:-limit]
        pipes_trin = matlab_variables['trin'][:,cut:-limit]
        pipes_trout = matlab_variables['trout'][:,cut:-limit]
        mass_rates_in_pipes = matlab_variables['pipes_mw_dyn'][:,cut:-limit]

        charges_at_nodes = np.zeros_like(consumptions)
        e_features = dict()
        for edge_idx in self.edges_nodes:
            msw = mass_rates_in_pipes[edge_idx, :]
            (st, ed) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx] # not rearranged in inverted edges because it is hard to remodify pandas dataframe
            nb_ = ed
            # if self._any_flow_inversion_on_the_edge(msw):
            if all(item <= 0.01 for item in msw):
                mass_rates_in_pipes[edge_idx, :] = np.abs(msw)
                # inverse nodes
                print(f'Edge {edge_idx+1} is inversed due to flux inversion!')
                self.edges_nodes[edge_idx] = (ed, st)
                nb_ = st
                self.inverted_edges_indices.append(edge_idx)

            e_features[edge_idx] = {
                'start node': self.edges_nodes[edge_idx][0],
                'end node': self.edges_nodes[edge_idx][1],
                'length': row['length'], # !!! Ici pas besoin de * 1000
                'diameter': row['Diameter'],
                'velocity': np.mean(np.abs(msw)) / (RHO * np.pi * (row['Diameter']/2)**2)
            }
            
            charges_at_nodes[nb_,:] = mass_rates_in_pipes[edge_idx, :] * CP * (nodes_supply_temperature_dynamic[nb_,:] - nodes_return_temperature_dynamic[nb_,:])
            # CHANGER ICI SI JE VEUX CONSIDERER DES GRAPHES ORIENTES
            self.adjacency_matrix[st, ed] = 1
            self.adjacency_matrix[ed, st] = self.adjacency_matrix[st, ed]

        self.edge_features_v2 = pd.DataFrame.from_records(e_features).T
        self.text = matlab_variables['text']
        self.text_dyn = np.zeros(shape=(matlab_variables['pipes_mw_dyn'].shape[1],))
        # for t in range(len(self.text_dyn)):
        #     i = int(t/60)
        #     self.text_dyn[t] = self.text[i]
        
        dict_inputs = {
            'Demands': np.abs(loads), # en kW
            'Real_Pc': consumptions,
            'Forecast_demands': forecast_demands, # verifier
            'mw': mass_rates_in_pipes,
            'Tr_node': nodes_return_temperature_dynamic,
            'Ts_node': nodes_supply_temperature_dynamic,
            'Chr_node': charges_at_nodes,
            'Tsin': pipes_tsin,
            'Tsout': pipes_tsout,
            'Trin': pipes_trin,
            'Trout': pipes_trout,
            'T_ext_dyn': self.text_dyn[cut:-limit],
        }
        
        return dict_inputs

    def generate_sequential_input_data_ecos(self, cluster_of_nodes: list):
        
        dict_inputs = self.dict_physical_values
        _, in_going_edges, out_going_edges, _ = self.get_cluster_qualities_and_identify_connecting_pipes(cluster_of_nodes) # at time = 0
        
        demands = dict_inputs['Forecast_demands'].copy()
        ms_rates = dict_inputs['mw'].copy()
        pipes_tsin = dict_inputs['Tsin'].copy()
        pipes_tsout = dict_inputs['Tsout'].copy()
        pipes_trin = dict_inputs['Trin'].copy()
        pipes_trout = dict_inputs['Trout'].copy()
        
        df_input_features = pd.DataFrame()
        iii = 0
            
        df_outputs = pd.DataFrame()
        ooo = 0
        
        for el in cluster_of_nodes:
            node_index = int(el)-1
            demands_node = demands[node_index,:].T
            df_input_features.insert(loc=iii, column=f'Demand {node_index+1}', value=demands_node)
            iii += 1
        
        for edge_idx in in_going_edges:
            (sti, endi) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length'] # !!!! PAS BESOIN DE *1000
            d = row['Diameter']

            tsin_edge = pipes_tsin[edge_idx,:]
            trout_edge = pipes_trout[edge_idx,:]
            
            weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:].T)))
            
            ts_in = tsin_edge.T
            df_input_features.insert(loc=iii, column=f'Tsin_pipe{edge_idx}->{sti+1}', value=ts_in*weight)
            iii +=1
            
            df_input_features.insert(loc=iii, column=f'Mwin_pipe{edge_idx}->{sti+1}', value=np.abs(ms_rates[edge_idx,:]))
            iii +=1
            
            tr_out = trout_edge.T  
            df_outputs.insert(loc=ooo, column=f'Trout_pipe{edge_idx}->{sti+1}', value=tr_out)
            ooo += 1
            
        for edge_idx in out_going_edges:
            (sti, endi) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']
            
            tsout_edge = pipes_tsout[edge_idx,:]
            trin_edge = pipes_trin[edge_idx,:]
            
            weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:].T)))
              
            ts_out = tsout_edge.T
            df_outputs.insert(loc=ooo, column=f'Tsout_pipe{edge_idx}->{endi+1}', value=ts_out)
            ooo += 1

            tr_in = trin_edge.T
            df_input_features.insert(loc=iii, column=f'Trin_pipe{edge_idx}->{endi+1}', value=tr_in*weight)
            iii += 1
            
            # df_input_features.insert(loc=iii, column=f'Mwin_pipe{edge_idx}->{sti+1}', value=np.abs(ms_rates[edge_idx,:]))
            # iii +=1

        return df_input_features, df_outputs
   
    def generate_sequential_input_data_idiap(self, cluster_of_nodes: list):
        # Here we do not consider the demands of junction nodes as they are zeros, bring no information to the ML
        
        dict_inputs = self.dict_physical_values
        _, in_going_edges, out_going_edges, _ = self.get_cluster_qualities_and_identify_connecting_pipes(cluster_of_nodes) # at time = 0
        
        demands = dict_inputs['Demands'].copy()
        ms_rates = dict_inputs['mw'].copy()
        pipes_tsin = dict_inputs['Tsin'].copy()
        pipes_tsout = dict_inputs['Tsout'].copy()
        pipes_trin = dict_inputs['Trin'].copy()
        pipes_trout = dict_inputs['Trout'].copy()
        
        df_input_features = pd.DataFrame()
        iii = 0
            
        df_outputs = pd.DataFrame()
        ooo = 0
        
        for el in cluster_of_nodes:
            if el in self.substations_nodes:
                node_index = int(el)-1
                demands_node = demands[node_index,:].T
                if not np.all(demands_node == 0.001): # some substations are turned off
                    df_input_features.insert(loc=iii, column=f'Demand {node_index+1}', value=demands_node)
                    iii += 1
                else:
                    print(f'Node {el} has not consumption, passed! Verify during test')
            elif el in self.producer_nodes:
                raise Exception(f'Source node {el} found in the treated cluster')
        
        for edge_idx in in_going_edges:
            (sti, endi) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']

            tsin_edge = pipes_tsin[edge_idx,:]
            trout_edge = pipes_trout[edge_idx,:]
            
            weight = np.exp(-1*(h*lng*d/CP/ms_rates[edge_idx,:].T))
            
            ts_in = tsin_edge.T
            df_input_features.insert(loc=iii, column=f'Tsin_pipe{edge_idx}->{sti+1}', value=ts_in)
            iii +=1
            
            tr_out = trout_edge.T  
            df_outputs.insert(loc=ooo, column=f'Trout_pipe{edge_idx}->{sti+1}', value=tr_out)
            ooo += 1
            
            df_input_features.insert(loc=iii, column=f'Mw_pipe{edge_idx}', value=np.abs(ms_rates[edge_idx,:].T))
            iii +=1
            
        for edge_idx in out_going_edges:
            (sti, endi) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']
            
            tsout_edge = pipes_tsout[edge_idx,:]
            trin_edge = pipes_trin[edge_idx,:]
            
            weight = np.exp(-1*(h*lng*d/CP/ms_rates[edge_idx,:].T))
              
            ts_out = tsout_edge.T
            df_outputs.insert(loc=ooo, column=f'Tsout_pipe{edge_idx}->{endi+1}', value=ts_out)
            ooo += 1

            tr_in = trin_edge.T
            df_input_features.insert(loc=iii, column=f'Trin_pipe{edge_idx}->{endi+1}', value=tr_in)
            iii += 1
            
            df_input_features.insert(loc=iii, column=f'Mw_pipe{edge_idx}', value=np.abs(ms_rates[edge_idx,:].T))
            iii +=1
            
        # Add ext temperatures
        text = dict_inputs['T_ext_dyn'].copy()
        df_input_features.insert(loc=iii, column='External_temp', value=text)

        return df_input_features, df_outputs
    
    def generate_sequential_input_data_idiap_v1(self, 
                                                cluster_of_nodes: list, 
                                                use_sum_demands: bool = False,
                                                avoid_constant: bool = True):
        # Here we do not consider the demands of junction nodes as they are zeros, bring no information to the ML
        
        dict_inputs = self.dict_physical_values
        _, in_going_edges, out_going_edges, _ = self.get_cluster_qualities_and_identify_connecting_pipes(cluster_of_nodes) # at time = 0
        
        demands = dict_inputs['Demands'].copy()
        ms_rates = dict_inputs['mw'].copy()
        pipes_tsin = dict_inputs['Tsin'].copy()
        pipes_tsout = dict_inputs['Tsout'].copy()
        pipes_trin = dict_inputs['Trin'].copy()
        pipes_trout = dict_inputs['Trout'].copy()
        
        df_input_features = pd.DataFrame()
        iii = 0
            
        df_outputs = pd.DataFrame()
        ooo = 0
        
        sum_demands = np.zeros_like(demands[0,:]).T
        if use_sum_demands:
            for el in cluster_of_nodes:
                if el in self.substations_nodes:
                    node_index = int(el)-1
                    demands_node = demands[node_index,:].T
                    sum_demands += demands_node
                    
                elif el in self.producer_nodes:
                    raise Exception(f'Source node {el} found in the treated cluster')

            df_input_features.insert(loc=iii, column=f'Sum_demands', value=sum_demands)
            iii += 1
            
        else:
            for el in cluster_of_nodes:
                if el in self.substations_nodes:
                    node_index = int(el)-1
                    demands_node = demands[node_index,:].T
                    if avoid_constant:
                        if not np.all(demands_node == 0.001): # some substations are turned off
                            df_input_features.insert(loc=iii, column=f'Demand {node_index+1}', value=demands_node)
                            iii += 1
                        else:
                            print(f'Node {el} has not consumption, passed! Verify during test')
                    else:
                        df_input_features.insert(loc=iii, column=f'Demand {node_index+1}', value=demands_node)
                        iii += 1
                        
                elif el in self.producer_nodes:
                    raise Exception(f'Source node {el} found in the treated cluster')
        
        for edge_idx in in_going_edges:
            (sti, endi) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']

            tsin_edge = pipes_tsin[edge_idx,:]
            trout_edge = pipes_trout[edge_idx,:]
            
            weight = np.exp(-1*(h*lng*d/CP/ms_rates[edge_idx,:].T))
            
            ts_in = tsin_edge.T
            df_input_features.insert(loc=iii, column=f'Tsin_pipe{edge_idx}->{sti+1}', value=ts_in)
            iii +=1
            
            tr_out = trout_edge.T  
            df_outputs.insert(loc=ooo, column=f'Trout_pipe{edge_idx}->{sti+1}', value=tr_out)
            ooo += 1
            
            df_input_features.insert(loc=iii, column=f'Mw_pipe{edge_idx}', value=np.abs(ms_rates[edge_idx,:].T))
            iii +=1
            
        for edge_idx in out_going_edges:
            (sti, endi) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']
            
            tsout_edge = pipes_tsout[edge_idx,:]
            trin_edge = pipes_trin[edge_idx,:]
            
            weight = np.exp(-1*(h*lng*d/CP/ms_rates[edge_idx,:].T))
              
            ts_out = tsout_edge.T
            df_outputs.insert(loc=ooo, column=f'Tsout_pipe{edge_idx}->{endi+1}', value=ts_out)
            ooo += 1

            tr_in = trin_edge.T
            df_input_features.insert(loc=iii, column=f'Trin_pipe{edge_idx}->{endi+1}', value=tr_in)
            iii += 1
            
            df_input_features.insert(loc=iii, column=f'Mw_pipe{edge_idx}', value=np.abs(ms_rates[edge_idx,:].T))
            iii +=1
            
        # Add ext temperatures
        # text = dict_inputs['T_ext_dyn'].copy()
        # df_input_features.insert(loc=iii, column='External_temp', value=text)

        return df_input_features, df_outputs
    
    def generate_sequential_input_data_idiap_v2(self, 
                                                cluster_of_nodes: list, 
                                                use_sum_demands: bool = False,
                                                avoid_constant: bool = True):
        # Here we do not consider the demands of junction nodes as they are zeros, bring no information to the ML
        
        dict_inputs = self.dict_physical_values
        _, in_going_edges, out_going_edges, _ = self.get_cluster_qualities_and_identify_connecting_pipes(cluster_of_nodes) # at time = 0
        
        demands = dict_inputs['Demands'].copy()
        ms_rates = dict_inputs['mw'].copy()
        pipes_tsin = dict_inputs['Tsin'].copy()
        pipes_tsout = dict_inputs['Tsout'].copy()
        pipes_trin = dict_inputs['Trin'].copy()
        pipes_trout = dict_inputs['Trout'].copy()
        
        df_input_features = pd.DataFrame()
        iii = 0
            
        df_outputs = pd.DataFrame()
        ooo = 0
        
        sum_demands = np.zeros_like(demands[0,:]).T
        if use_sum_demands:
            for el in cluster_of_nodes:
                if el in self.substations_nodes:
                    node_index = int(el)-1
                    demands_node = demands[node_index,:].T
                    sum_demands += demands_node
                elif el in self.producer_nodes:
                    raise Exception(f'Source node {el} found in the treated cluster')
                
            df_input_features.insert(loc=iii, column=f'Sum_demands', value=sum_demands)
            iii += 1
        
        else:
            for el in cluster_of_nodes:
                if el in self.substations_nodes:
                    node_index = int(el)-1
                    demands_node = demands[node_index,:].T
                    if avoid_constant:
                        if np.all(demands_node == 0.001) or np.all(demands_node == 0.0): # some substations are turned off
                            print(f'Node {el} has not consumption, passed! Verify during test')
                        else:
                            df_input_features.insert(loc=iii, column=f'Demand {node_index+1}', value=demands_node)
                            iii += 1
                    else:
                        df_input_features.insert(loc=iii, column=f'Demand {node_index+1}', value=demands_node)
                        iii += 1
                        
                elif el in self.producer_nodes:
                    raise Exception(f'Source node {el} found in the treated cluster')
        
        for edge_idx in in_going_edges:
            (sti, endi) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']

            tsin_edge = pipes_tsin[edge_idx,:]
            trout_edge = pipes_trout[edge_idx,:]
            
            weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:].T)))
            
            ts_in = tsin_edge.T
            df_input_features.insert(loc=iii, column=f'Tsin_pipe{edge_idx}->{sti+1}', value=ts_in*weight)
            iii +=1
            
            tr_out = trout_edge.T  
            df_outputs.insert(loc=ooo, column=f'Trout_pipe{edge_idx}->{sti+1}', value=tr_out)
            ooo += 1
            
            # df_input_features.insert(loc=iii, column=f'Mw_pipe{edge_idx}', value=np.abs(ms_rates[edge_idx,:].T))
            # iii +=1
            
        for edge_idx in out_going_edges:
            (sti, endi) = self.edges_nodes[edge_idx]
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']
            
            tsout_edge = pipes_tsout[edge_idx,:]
            trin_edge = pipes_trin[edge_idx,:]
            
            weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:].T)))
              
            ts_out = tsout_edge.T
            df_outputs.insert(loc=ooo, column=f'Tsout_pipe{edge_idx}->{endi+1}', value=ts_out)
            ooo += 1

            tr_in = trin_edge.T
            df_input_features.insert(loc=iii, column=f'Trin_pipe{edge_idx}->{endi+1}', value=tr_in* weight)
            iii += 1
            
            # df_input_features.insert(loc=iii, column=f'Mw_pipe{edge_idx}', value=np.abs(ms_rates[edge_idx,:].T))
            # iii +=1
            
        # Add ext temperatures
        # text = dict_inputs['T_ext_dyn'].copy()
        # df_input_features.insert(loc=iii, column='External_temp', value=text)

        return df_input_features, df_outputs
    
    def generate_sequential_input_data_idiap_v3(self, cluster_of_nodes: list, use_sum_demands=False):
        """
            This generates data for new version cluster using Demands (sum or vectors), Tsout*Win, Trout*Win
        """
        # Here we do not consider the demands of junction nodes as they are zeros, bring no information to the ML
        
        dict_inputs = self.dict_physical_values
        _, in_going_edges, upstream_nodes, out_going_edges, downstream_nodes = self.get_cluster_interfaces(cluster_of_nodes)

        demands = dict_inputs['Demands'].copy()
        ms_rates = dict_inputs['mw'].copy()
        pipes_tsin = dict_inputs['Tsin'].copy()
        pipes_tsout = dict_inputs['Tsout'].copy()
        pipes_trin = dict_inputs['Trin'].copy()
        pipes_trout = dict_inputs['Trout'].copy()
        nodes_ts = dict_inputs['Ts_node'].copy()
        nodes_tr = dict_inputs['Tr_node'].copy()
        
        df_input_features = pd.DataFrame()
        iii = 0
            
        df_outputs = pd.DataFrame()
        ooo = 0

        if use_sum_demands:
            sum_demands = np.zeros_like(demands[0, :].T)
            for el in cluster_of_nodes:
                node_index = int(el)-1
                sum_demands += demands[node_index,:].T

            df_input_features.insert(loc=iii, column=f'Demand_sum', value=sum_demands)
            iii += 1

        else:
            for el in cluster_of_nodes:
                node_index = int(el)-1
                demands_node = demands[node_index,:].T
                value_1 = demands_node[0]
                if np.all(demands_node == value_1):
                    continue
                else:
                    df_input_features.insert(loc=iii, column=f'Demand_{node_index+1}', value=demands_node)
                    iii += 1
        
        for edge_idx in in_going_edges:
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']

            tsout_edge = pipes_tsout[edge_idx,:]
            weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:]).T))
            
            ts_out = tsout_edge.T
            df_input_features.insert(loc=iii, column=f'TsFeature_{edge_idx}', value=weight*ts_out)
            iii +=1
            
        for edge_idx in out_going_edges:
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']
            
            trout_edge = pipes_trout[edge_idx,:]
            weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:]).T))
            tr_out = trout_edge.T

            df_input_features.insert(loc=iii, column=f'TrFeature_{edge_idx}', value=weight*tr_out)
            iii += 1

        for up_node in upstream_nodes: # already in python index
            tr_boundary = nodes_tr[up_node, :]
            df_outputs.insert(loc=ooo, column=f'Prediction_{up_node}', value=tr_boundary)
            ooo += 1

        for down_node in downstream_nodes:
            ts_boundary = nodes_ts[down_node, :]
            df_outputs.insert(loc=ooo, column=f'Prediction_{down_node}', value=ts_boundary)
            ooo += 1
        
        return df_input_features, df_outputs
    
    def generate_sequential_input_data_idiap_v4(self, cluster_of_nodes: list, use_sum_demands=False):
        """
            This generates data for new version cluster using Demands (sum or vectors), Hsin, Hrin
        """
        # Power in as input features
        
        dict_inputs = self.dict_physical_values
        _, in_going_edges, upstream_nodes, out_going_edges, downstream_nodes = self.get_cluster_interfaces(cluster_of_nodes)

        demands = dict_inputs['Demands'].copy()
        ms_rates = dict_inputs['mw'].copy()

        pipes_tsout = dict_inputs['Tsout'].copy()
        pipes_trout = dict_inputs['Trout'].copy()

        nodes_ts = dict_inputs['Ts_node'].copy()
        nodes_tr = dict_inputs['Tr_node'].copy()
        
        df_input_features = pd.DataFrame()
        iii = 0
            
        df_outputs = pd.DataFrame()
        ooo = 0
            
        if use_sum_demands:
            sum_demands = np.zeros_like(demands[0, :].T)
            for el in cluster_of_nodes:
                node_index = int(el)-1
                sum_demands += demands[node_index,:].T

            df_input_features.insert(loc=iii, column=f'Demand_sum', value=sum_demands)
            iii += 1

        else:
            for el in cluster_of_nodes:
                node_index = int(el)-1
                demands_node = demands[node_index,:].T
                value_1 = demands_node[0]
                if np.all(demands_node == value_1):
                    continue
                else:
                    df_input_features.insert(loc=iii, column=f'Demand_{node_index+1}', value=demands_node)
                    iii += 1
        
        for edge_idx in in_going_edges:
            row = self.edge_features.iloc[edge_idx]
            # h = row['h']
            # lng = row['length']
            # d = row['Diameter']

            tsout_edge = pipes_tsout[edge_idx,:]
            H_out = np.abs(ms_rates[edge_idx, :]) * CP * tsout_edge
            # weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:]).T))
            
            df_input_features.insert(loc=iii, column=f'EnthalpyS_in_{edge_idx}', value=H_out.T)
            iii +=1
            
        for edge_idx in out_going_edges:
            row = self.edge_features.iloc[edge_idx]
            
            trout_edge = pipes_trout[edge_idx,:]
            H_out = np.abs(ms_rates[edge_idx, :])  * CP * trout_edge

            df_input_features.insert(loc=iii, column=f'EnthalpyR_in_{edge_idx}', value=H_out.T)
            iii += 1

        for up_node in upstream_nodes: # already in python index
            tr_boundary = nodes_tr[up_node, :]
            df_outputs.insert(loc=ooo, column=f'Prediction_{up_node}', value=tr_boundary)
            ooo += 1

        for down_node in downstream_nodes:
            ts_boundary = nodes_ts[down_node, :]
            df_outputs.insert(loc=ooo, column=f'Prediction_{down_node}', value=ts_boundary)
            ooo += 1
        
        return df_input_features, df_outputs
    
    def generate_sequential_input_data_idiap_v5(self, cluster_of_nodes: list, use_sum_demands=False):
        """
            This generates data for new version cluster using Demands (sum or vectors), Tsout, Mws, Trout, Mwr
        """
        # Temperature and mw separated as input features
        
        dict_inputs = self.dict_physical_values
        _, in_going_edges, upstream_nodes, out_going_edges, downstream_nodes = self.get_cluster_interfaces(cluster_of_nodes)

        demands = dict_inputs['Demands'].copy()
        ms_rates = dict_inputs['mw'].copy()

        pipes_tsout = dict_inputs['Tsout'].copy()
        pipes_trout = dict_inputs['Trout'].copy()
        
        nodes_ts = dict_inputs['Ts_node'].copy()
        nodes_tr = dict_inputs['Tr_node'].copy()
        
        df_input_features = pd.DataFrame()
        iii = 0
            
        df_outputs = pd.DataFrame()
        ooo = 0
            
        if use_sum_demands:
            sum_demands = np.zeros_like(demands[0, :].T)
            for el in cluster_of_nodes:
                node_index = int(el)-1
                sum_demands += demands[node_index,:].T

            df_input_features.insert(loc=iii, column=f'Demand_sum', value=sum_demands)
            iii += 1

        else:
            for el in cluster_of_nodes:
                node_index = int(el)-1
                demands_node = demands[node_index,:].T
                value_1 = demands_node[0]
                if np.all(demands_node == value_1):
                    continue
                else:
                    df_input_features.insert(loc=iii, column=f'Demand_{node_index+1}', value=demands_node)
                    iii += 1
        
        for edge_idx in in_going_edges:
            mwf_edge = ms_rates[edge_idx, :]
            tsout_edge = pipes_tsout[edge_idx,:]
            
            df_input_features.insert(loc=iii, column=f'TsFeature_{edge_idx}', value=tsout_edge.T)
            iii +=1
            df_input_features.insert(loc=iii, column=f'MwFeature_{edge_idx}', value=mwf_edge.T)
            iii +=1
            
        for edge_idx in out_going_edges:
            mwf_edge = ms_rates[edge_idx, :]
            trout_edge = pipes_trout[edge_idx,:]

            df_input_features.insert(loc=iii, column=f'TrFeature_{edge_idx}', value=trout_edge.T)
            iii += 1
            df_input_features.insert(loc=iii, column=f'MwFeature_{edge_idx}', value=mwf_edge.T)
            iii += 1

        for up_node in upstream_nodes: # already in python index
            tr_boundary = nodes_tr[up_node, :]
            df_outputs.insert(loc=ooo, column=f'Prediction_{up_node}', value=tr_boundary)
            ooo += 1

        for down_node in downstream_nodes:
            ts_boundary = nodes_ts[down_node, :]
            df_outputs.insert(loc=ooo, column=f'Prediction_{down_node}', value=ts_boundary)
            ooo += 1
        
        return df_input_features, df_outputs
    
    def generate_sequential_input_data_idiap_v3_sum(self, cluster_of_nodes: list):
        # Here we do not consider the demands of junction nodes as they are zeros, bring no information to the ML
        
        dict_inputs = self.dict_physical_values
        _, in_going_edges, upstream_nodes, out_going_edges, downstream_nodes = self.get_cluster_interfaces(cluster_of_nodes)

        demands = dict_inputs['Demands'].copy()
        ms_rates = dict_inputs['mw'].copy()
        pipes_tsin = dict_inputs['Tsin'].copy()
        pipes_tsout = dict_inputs['Tsout'].copy()
        pipes_trin = dict_inputs['Trin'].copy()
        pipes_trout = dict_inputs['Trout'].copy()
        nodes_ts = dict_inputs['Ts_node'].copy()
        nodes_tr = dict_inputs['Tr_node'].copy()
        
        df_input_features = pd.DataFrame()
        iii = 0
            
        df_outputs = pd.DataFrame()
        ooo = 0
        
        sum_demands = np.zeros_like(demands[0, :].T)
        for el in cluster_of_nodes:
            node_index = int(el)-1
            sum_demands += demands[node_index,:].T

        df_input_features.insert(loc=iii, column=f'Demand_sum', value=sum_demands)
        iii += 1
        
        for edge_idx in in_going_edges:
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']

            tsout_edge = pipes_tsout[edge_idx,:]
            weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:]).T))
            
            ts_out = tsout_edge.T
            df_input_features.insert(loc=iii, column=f'TsFeature_{edge_idx}', value=weight*ts_out)
            iii +=1
            
        for edge_idx in out_going_edges:
            row = self.edge_features.iloc[edge_idx]
            h = row['h']
            lng = row['length']
            d = row['Diameter']
            
            trout_edge = pipes_trout[edge_idx,:]
            weight = np.exp(-1*(h*lng*d/CP/np.abs(ms_rates[edge_idx,:]).T))
            tr_out = trout_edge.T

            df_input_features.insert(loc=iii, column=f'TrFeature_{edge_idx}', value=weight*tr_out)
            iii += 1

        for up_node in upstream_nodes: # already in python index
            tr_boundary = nodes_tr[up_node, :]
            df_outputs.insert(loc=ooo, column=f'Prediction_{up_node}', value=tr_boundary)
            ooo += 1

        for down_node in downstream_nodes:
            ts_boundary = nodes_ts[down_node, :]
            df_outputs.insert(loc=ooo, column=f'Prediction_{down_node}', value=ts_boundary)
            ooo += 1
        
        return df_input_features, df_outputs

    def get_cluster_qualities_and_identify_connecting_pipes(self, nodes_in_cluster: list):
        """Computes the qualities of clusters for undirected and the connecting pipes

        Args:
            nodes_in_cluster (list): Cluster of nodes
            
        Returns:
            tuple: inner edges, in going edges, out going edges, qualities  [density, total inner degree, total external degree, cluster volume, cut size, cut ratio, conductance, max diameter]
        """
        internal_edges_idx = []
        external_edges_idx_pointing_in = []
        external_edges_idx_pointing_out = []
        inner_pipes_total_length = [] # Longueur totale du pipe
        
        pipes = {}
        nodes_internal_indegree = {}
        nodes_external_indegree = {}
        nodes_internal_outdegree = {}
        nodes_external_outdegree = {}
        
        for node in nodes_in_cluster:
            nodes_internal_indegree[node]=0
            nodes_external_indegree[node]=0
            nodes_internal_outdegree[node]=0
            nodes_external_outdegree[node]=0
        
        # on cherche dans la dict
        for edge_idx in self.edges_nodes:
            (st_n, en_n) = self.edges_nodes[edge_idx]
            if (st_n+1) in nodes_in_cluster:
                
                if (en_n+1) in nodes_in_cluster:
                    # ca veut dire que c'est une connexion interne
                    internal_edges_idx.append(edge_idx)
                    nodes_internal_outdegree[st_n+1] += 1  
                    nodes_internal_indegree[en_n+1] += 1
                else:
                    # ca veut dire que c'est une connexion externe
                    external_edges_idx_pointing_out.append(edge_idx)
                    nodes_external_outdegree[st_n+1] += 1
            
            elif (en_n+1) in nodes_in_cluster and (st_n+1) not in nodes_in_cluster:
                external_edges_idx_pointing_in.append(edge_idx)
                nodes_external_indegree[en_n+1] += 1
                
        max_diameter = 0
        for i in range(len(nodes_in_cluster)):
            node_i_indx = nodes_in_cluster[i] - 1
            for j in range(i+1, len(nodes_in_cluster)):
                node_j_indx = nodes_in_cluster[j] - 1
                d_i_j = np.linalg.norm((np.array(self.nodes_coordinates[node_i_indx]) - np.array(self.nodes_coordinates[node_j_indx])))
                max_diameter = max(max_diameter, d_i_j)
          
        # Pour eviter les repetitions on prend un set, similaire à HashSet pour C#
        inner_edges = set(internal_edges_idx)
        in_going_edges = set(external_edges_idx_pointing_in)
        out_going_edges = set(external_edges_idx_pointing_out)
        
        n_e = len(inner_edges)
        n_c = len(nodes_in_cluster)
        
        if n_c == 1:
            inner_density = 0
        else:
            inner_density = n_e / (n_c * (n_c -1)) # Density for directed graphs
            
        inner_degree = n_e
        scaled_density = n_c * inner_density # (Vinh-Loc Dao et al., 2018)
        external_degree = len(in_going_edges) + len(out_going_edges)
        
        # https://www.cis.upenn.edu/~cis5150/cis515-15-spectral-clust-chap5.pdf
        # https://www.cs.purdue.edu/homes/dgleich/publications/Gleich%202005%20-%20hierarchical%20directed%20spectral.pdf
        # Volume set of nodes = Sum vol(node) wher vol(node) = total degree
        # Volume of a cut = total out degree of cut = cut size
        # Cut ratio = cut size / n_c where cut size = sum of external connections
        # Normalized cut = cut size * (1/vol(set S) + 1/vol(set S_bar))
        # Conductance = volume cut (S) / min(vol set S, vol set S_bar) in our case vol set S < (always) vol set S_bar
        
        # Basic qualities
        total_cluster_degree = inner_degree + external_degree
        # Interesting qualities
        cut_size = external_degree
        cut_ratio = cut_size / n_c
        conductance = cut_size / total_cluster_degree
        
        nodes_outdegree_fraction = []
        nodes_indegree_fraction = [] # in from external edges
        for node in nodes_external_outdegree:
            total_outdegree = nodes_external_outdegree[node]+nodes_internal_outdegree[node]
            if total_outdegree == 0:
                nodes_outdegree_fraction.append(0.0) # Peut arriver pour les noeuds de bout de réseaux
            else:
                nodes_outdegree_fraction.append(nodes_external_outdegree[node]/(nodes_external_outdegree[node]+nodes_internal_outdegree[node]))
        for node in nodes_external_indegree:
            total_indegree = nodes_external_indegree[node]+nodes_internal_indegree[node]
            if total_indegree == 0:
                nodes_indegree_fraction.append(0.0) # Normalement que pour les sources
            else:
                nodes_indegree_fraction.append(nodes_external_indegree[node]/(nodes_external_indegree[node]+nodes_internal_indegree[node]))
        
        average_outdegree_fraction = np.mean(np.array(nodes_outdegree_fraction))
        max_outdegree_fraction = np.max(np.array(nodes_outdegree_fraction))
        average_indegree_fraction = np.mean(np.array(nodes_indegree_fraction))
        max_indegree_fraction = np.max(np.array(nodes_indegree_fraction))
        
        # print(nodes_internal_indegree.values())
        # Qualities = [density, total inner degree, total external degree, cluster volume, cut size, cut ratio, conductance, cut value, max diameter]
        qualities = {
            # Internal degree and connectivity
            'density': inner_density,
            'scaled_density': scaled_density,
            'nodes_mean_internal_indegree': sum(nodes_internal_indegree.values()) / len(nodes_internal_indegree),
            'nodes_max_internal_indegree': max(nodes_internal_indegree.values()),
            'nodes_mean_internal_outdegree': sum(nodes_internal_outdegree.values()) / len(nodes_internal_outdegree),
            'nodes_max_internal_outdegree': max(nodes_internal_outdegree.values()),
            
            # External degree and connectivity
            'average_outdegree_fraction': average_outdegree_fraction,
            'max_outdegree_fraction': max_outdegree_fraction,
            'average_indegree_fraction': average_indegree_fraction,
            'max_indegree_fraction': max_indegree_fraction,
            'cut_size': cut_size,
            'cut_ratio': cut_ratio,
            'conductance': conductance,
            
            # Surface
            'max_diameter': max_diameter,
        }
        return inner_edges, in_going_edges, out_going_edges, qualities
    
    def get_cluster_interfaces(self, nodes_in_cluster: list):
        """Computes the cluster edges and nodes interfaces

        Args:
            nodes_in_cluster (list): Cluster of nodes
            
        Returns:
            tuple: inner edges, in going edges, out going edges, qualities  [density, total inner degree, total external degree, cluster volume, cut size, cut ratio, conductance, max diameter]
        """
        internal_edges_idx = []
        external_edges_idx_pointing_in = []
        external_edges_idx_pointing_out = []
        
        upstream_nodes = []
        downstream_nodes = []
        
        # on cherche dans la dict
        for edge_idx in self.edges_nodes:
            (st_n, en_n) = self.edges_nodes[edge_idx]
            if (st_n+1) in nodes_in_cluster:
                
                if (en_n+1) in nodes_in_cluster:
                    # ca veut dire que c'est une connexion interne
                    internal_edges_idx.append(edge_idx)
                else:
                    # ca veut dire que c'est une connexion externe
                    external_edges_idx_pointing_out.append(edge_idx)
                    downstream_nodes.append(st_n) # Python indexed
            
            else:
                if (en_n+1) in nodes_in_cluster:
                    external_edges_idx_pointing_in.append(edge_idx)
                    upstream_nodes.append(en_n)
                
        # Pour eviter les repetitions on prend un set, similaire à HashSet pour C#
        inner_edges = set(internal_edges_idx)
        in_going_edges = set(external_edges_idx_pointing_in)
        out_going_edges = set(external_edges_idx_pointing_out)

        upstream_nodes_interfaces = set(upstream_nodes)
        downstream_nodes_interfaces = set(downstream_nodes)
        
        return inner_edges, in_going_edges, upstream_nodes_interfaces, out_going_edges, downstream_nodes_interfaces
