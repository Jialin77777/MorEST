import scanpy as sc
import anndata
import pandas as pd
import numpy as np
import os
import time
import logging
#from multiprocessing import Pool
import itertools
import json
import pickle
import gzip
# from qpsolvers.solvers.qpswift_ import qpswift_solve_qp

data_type = 'float32'


import matplotlib as mpl
from matplotlib import rcParams
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

from .utils import *
from .utils_CTI_new import *
# num_cpus = psutil.cpu_count(logical=False) 
# os.environ["PYTHONPATH"] = os.getcwd()+ ":" + os.environ.get("PYTHONPATH", "")
# ray.shutdown()
# ray.init(num_cpus=num_cpus-2,_temp_dir='/tmp/ray')

import copy


class SpatialScopeCTI_new:
    def __init__(self,tissue,is_show, out_dir, ST_Data, SC_Data, cell_class_column = 'cell_type', InitProp = None):
        self.tissue = tissue
        self.out_dir = out_dir 
        self.ST_Data = ST_Data
        self.SC_Data = SC_Data
        self.cell_class_column = cell_class_column
        self.is_show = is_show
        
        if not os.path.exists(out_dir) and self.is_show:
            os.mkdir(out_dir)
        if not os.path.exists(os.path.join(out_dir,tissue)) and self.is_show:
            os.mkdir(os.path.join(out_dir,tissue))
        
        self.out_dir = os.path.join(out_dir,tissue)
        loggings = configure_logging(os.path.join(self.out_dir,'logs'), is_show=self.is_show)
        self.loggings = loggings 
        self.LoadData(self.ST_Data, self.SC_Data, cell_class_column = self.cell_class_column)
        self.InitProp = InitProp
        
        
    def LoadData(self, ST_Data, SC_Data, cell_class_column = 'cell_type'):
        # sp_adata = anndata.read_h5ad(ST_Data)
        # sc_adata = anndata.read_h5ad(SC_Data)
        sp_adata = ST_Data
        sc_adata = SC_Data
        sp_adata.obs_names_make_unique()
        sp_adata.var_names_make_unique()
        sc_adata.obs_names_make_unique()
        sc_adata.var_names_make_unique()

        if 'Marker' in sc_adata.var.keys():
            sel_genes = sc_adata.var.index[sc_adata.var['Marker']]
            sp_adata = sp_adata[:,sp_adata.var.index.isin(sel_genes)]

        # cell_class_column = args.cell_class_column

        if sp_adata.X.max()<30:
            try:
                sp_adata.X = np.exp(sp_adata.X) - 1
            except:
                sp_adata.X = np.exp(sp_adata.X.toarray()) - 1
        
        if sc_adata.X.max()<30:
            try:
                sc_adata.X = np.exp(sc_adata.X) - 1
            except:
                sc_adata.X = np.exp(sc_adata.X.toarray()) - 1
            sc.pp.normalize_total(sc_adata, inplace=True)
            
        self.sp_adata = sp_adata
        self.sc_adata = sc_adata
        self.cell_class_column = cell_class_column
        
        
    def WarmStart(self,hs_ST,UMI_min_sigma = 300):
        self.LoadLikelihoodTable()
        
        counts = self.sp_adata.to_df().T
        if hs_ST:
            UMI_min = 20
            if 'z' in self.sp_adata.obs.columns:
                coords = self.sp_adata.obs[['x', 'y', 'z']]
            else:
                coords = self.sp_adata.obs[['x', 'y']]
        else:
            UMI_min =100
            if self.sp_adata.obsm['spatial'].shape[1] == 2:
                coords = pd.DataFrame(self.sp_adata.obsm['spatial'], index = counts.columns, columns = ['x', 'y'])
                self.loggings.info('A single ST data with spatial location shape: {}'.format(self.sp_adata.obsm['spatial'].shape))
            elif self.sp_adata.obsm['spatial'].shape[1] == 3:
                coords = pd.DataFrame(self.sp_adata.obsm['spatial'], index = counts.columns, columns = ['x', 'y', 'z'])
                self.loggings.info('3D aligned ST data with spatial location shape: {}'.format(self.sp_adata.obsm['spatial'].shape))
            else:
                self.loggings.error('Wrong spatial location shape: {}'.format(self.sp_adata.obsm['spatial'].shape))
                sys.exit()
        UMI_min = min(UMI_min,UMI_min_sigma)
        nUMI = pd.DataFrame(np.array(self.sp_adata.X.sum(-1)), index = self.sp_adata.obs.index)
        puck = SpatialRNA(coords, counts, nUMI)
        counts = self.sc_adata.to_df().T
        cell_types = pd.DataFrame(self.sc_adata.obs[self.cell_class_column])
        nUMI = pd.DataFrame(self.sc_adata.to_df().T.sum(0))
        reference = Reference(counts, cell_types, nUMI, loggings=self.loggings)
        myRCTD = create_RCTD(puck, reference, max_cores = 22, UMI_min=UMI_min, UMI_min_sigma = UMI_min_sigma, loggings = self.loggings)
        myRCTD = run_RCTD(myRCTD, self.Q_mat_all, self.X_vals_loc, loggings = self.loggings)
        self.InitProp = myRCTD
        if self.is_show:
            import pickle
            with open(os.path.join(self.out_dir, 'InitProp.pickle'), 'wb') as handle:
                pickle.dump(self.InitProp, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return self.InitProp
        
    def LoadLikelihoodTable(self):
        with gzip.open(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))+'/extdata/Q_mat_1_1.txt.gz','rt') as f:
            lines = f.readlines()
        with gzip.open(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))+'/extdata/Q_mat_1_2.txt.gz','rt') as f:
            lines += f.readlines()

        Q1 = {}
        for i in range(len(lines)):
            if i == 61:
                Q1[str(72)] = np.reshape(np.array(lines[i].split(' ')).astype(np.float64), (2536, 103)).T
            elif i == 62:
                Q1[str(74)] = np.reshape(np.array(lines[i].split(' ')).astype(np.float64), (2536, 103)).T
            else:
                Q1[str(i + 10)] = np.reshape(np.array(lines[i].split(' ')).astype(np.float64), (2536, 103)).T

        with gzip.open(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))+'/extdata/Q_mat_2_1.txt.gz','rt') as f:
            lines2 = f.readlines()
        with gzip.open(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))+'/extdata/Q_mat_2_2.txt.gz','rt') as f:
            lines2 += f.readlines()

        Q2 = {}
        for i in range(len(lines2)):
            Q2[str(int(i * 2 + 76))] = np.reshape(np.array(lines2[i].split(' ')).astype(np.float64), (2536, 103)).T

        Q_mat_all = Q1 | Q2

        with open(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))+'/extdata/X_vals.txt') as f:
            lines_X = f.readlines()

        X_vals_loc = np.array([float(lines_X_item.strip()) for lines_X_item in lines_X])
        
        self.Q_mat_all = Q_mat_all
        self.X_vals_loc = X_vals_loc
        
    #修改
    def CellTypeIdentification(self, nu = 10 , n_neighbo = 100, hs_ST = False, UMI_min_sigma = 300):
        cell_locations = self.sp_adata.uns['cell_locations'].copy()
        image_type = self.sp_adata.uns['image_type'].copy()
        if self.InitProp is not None:
            self.WarmStart(hs_ST=hs_ST, UMI_min_sigma = UMI_min_sigma)
        elif not os.path.exists(os.path.join(self.out_dir, 'InitProp.pickle')):
            self.WarmStart(hs_ST=hs_ST, UMI_min_sigma = UMI_min_sigma)
        elif os.path.exists(os.path.join(self.out_dir, 'InitProp.pickle')):
            self.loggings.info('Loading existing InitProp, no need to warmstart')
            with open(os.path.join(self.out_dir, 'InitProp.pickle'), 'rb') as handle:
                self.InitProp = pickle.load(handle)
                self.LoadLikelihoodTable()
        valid_indices = cell_locations['spot_index'].isin(self.InitProp['results'].index.values)
        # ---- 统计删了多少（放在 valid_indices 计算之后、loc 之前）----
        keep_spots   = set(self.InitProp['results'].index.values)
        n_cells_all  = len(cell_locations)
        n_spots_all  = cell_locations['spot_index'].nunique()

        valid_indices = cell_locations['spot_index'].isin(keep_spots)
        n_cells_keep  = int(valid_indices.sum())
        n_cells_drop  = n_cells_all - n_cells_keep
        drop_spots    = set(cell_locations.loc[~valid_indices, 'spot_index'].unique())

        print(f"[DEBUG] cells: before={n_cells_all}, keep={n_cells_keep}, drop={n_cells_drop}")
        print(f"[DEBUG] spots: before={n_spots_all}, keep={len(keep_spots)}, drop={len(drop_spots)}")
        print("[DEBUG] dropped spot_index (sample):", list(drop_spots)[:10])
        
        cell_locations = cell_locations.loc[valid_indices]
        image_type = image_type.loc[valid_indices]
        
        # print(">>> type(valid_indices):", type(valid_indices))
        # print(">>> valid_indices.shape:", valid_indices.shape)
        # print(">>> valid_indices.index[:5]:", valid_indices.index[:5])
        # print(">>> valid_indices.values[:5]:", valid_indices.values[:5])

        # print(">>> type(image_type):", type(image_type))
        # print(">>> image_type.shape:", image_type.shape)
        # print(">>> image_type.index[:5]:", image_type.index[:5])

        # print(">>> type(cell_locations):", type(cell_locations))
        # print(">>> cell_locations.shape:", cell_locations.shape)
        # print(">>> cell_locations.index[:5]:", cell_locations.index[:5])

        # print(">>> Index aligned:", valid_indices.index.equals(image_type.index))
        
        # import pdb; pdb.set_trace() 

        # filtered_indices = cell_locations.index
        # image_type = image_type.loc[image_type.index.intersection(filtered_indices)]

        CellTypeLabel = SingleCellTypeIdentification(self.InitProp, cell_locations, image_type, 'spot_index', self.Q_mat_all, self.X_vals_loc, nu = nu, n_epoch = 8, n_neighbo = n_neighbo, loggings = self.loggings, hs_ST = hs_ST)
        label2ct = CellTypeLabel['label2ct']
        discrete_label = CellTypeLabel['discrete_label'].copy()
        discrete_label['discrete_label_ct'] = label2ct.iloc[discrete_label['discrete_label']].values.squeeze()
        if self.is_show:
            discrete_label.to_csv(os.path.join(self.out_dir, 'CellTypeLabel_nu' + str(nu) + '.csv'))
        self.sp_adata.uns['cell_locations'] = discrete_label
        self.sp_adata.uns['image_type'] = image_type
        
        if hs_ST:
            fig, ax = plt.subplots(figsize=(10,8.5),dpi=100)
            sns.scatterplot(data=discrete_label, x="x",y="y",s=10,hue='discrete_label_ct',palette='tab20',legend=True)
            plt.axis('off')
            plt.legend(bbox_to_anchor=(0.97, .98),framealpha=0)
            if self.is_show:
                plt.savefig(os.path.join(self.out_dir, 'estemated_ct_label.png'))
            plt.close()
        
        else:
            if self.sp_adata.obsm['spatial'].shape[1] == 2:
                fig, ax = plt.subplots(1,1,figsize=(14, 8),dpi=200)
                PlotVisiumCells(self.sp_adata,"discrete_label_ct",size=0.4,alpha_img=0.4,lw=0.4,palette='tab20',ax=ax)
                if self.is_show:
                    plt.savefig(os.path.join(self.out_dir, 'estemated_ct_label.png'))
                plt.close()
                
        # estimate platform batch effect
        add_genes = np.array(self.sp_adata.var.index[self.sp_adata.var.index.isin(self.sc_adata.var.index)])
        self.sp_adata_be = self.sp_adata[:,add_genes].copy()

        counts = self.sp_adata_be.to_df().T
        
        if hs_ST:
            if 'z' in self.sp_adata.obs.columns:
                coords = self.sp_adata.obs[['x', 'y', 'z']]
            else:
                coords = self.sp_adata.obs[['x', 'y']]
        else:
            if self.sp_adata.obsm['spatial'].shape[1] == 2:
                coords = pd.DataFrame(self.sp_adata.obsm['spatial'], index = counts.columns, columns = ['x', 'y'])
            elif self.sp_adata.obsm['spatial'].shape[1] == 3:
                coords = pd.DataFrame(self.sp_adata.obsm['spatial'], index = counts.columns, columns = ['x', 'y', 'z'])
            else:
                self.loggings.error('Wrong spatial location shape: {}'.format(self.sp_adata.obsm['spatial'].shape))
                sys.exit()
        nUMI = pd.DataFrame(np.array(self.sp_adata_be.X.sum(-1)), index = self.sp_adata_be.obs.index)
        puck = SpatialRNA(coords, counts, nUMI)
        counts = self.sc_adata.to_df().T
        cell_types = pd.DataFrame(self.sc_adata.obs[self.cell_class_column])
        nUMI = pd.DataFrame(self.sc_adata.to_df().T.sum(0))
        reference = Reference(counts, cell_types, nUMI, loggings=self.loggings)
        estimated_be = calculate_batch_effect(puck, reference, add_genes, max_cores = 22, loggings = self.loggings)
            
        sp_data = self.sp_adata_be.copy()
        sc_data = self.sc_adata.copy()
        
        ## visualize estimated_be
        genes = sp_data.var.index
        sp_data_be = sp_data.copy()[:, genes]
        sc_data_be = sc_data.copy()[:,genes]


        log_gamma = np.array(np.log2(sp_data_be.X.mean(0) / sc_data_be.X.mean(0))).squeeze()
        exponential_gamma = estimated_be[genes]

        index_nan = np.isnan(exponential_gamma)
        index_0 = exponential_gamma == 0
        index_inf = np.isinf(exponential_gamma)
        gamma_plot = pd.DataFrame()
        gamma_plot['reference batch effect'] = log_gamma[~(index_nan | index_0 | index_inf)]
        gamma_plot['estimated'] = np.array(np.log(exponential_gamma[~(index_nan | index_0 | index_inf)]/ sc_data_be.X.sum(-1).mean() * sp_data_be.X.sum(-1).mean()))

        with mpl.rc_context({'figure.figsize': (10, 10)}):
            sns.scatterplot(data = gamma_plot, x = 'reference batch effect', y = 'estimated')
            plt.plot(np.arange(-10,10,1), np.arange(-10,10,1))
            plt.xlim([-10, 10])
            plt.ylim([-10, 10])
            plt.title('estimated batch effect')
            if self.is_show:
                plt.savefig(os.path.join(self.out_dir, 'estimated_batch_effect.png'))
        #     plt.show()
            plt.close()

            
        # save data
        self.sp_adata_be.var['estimated_be'] = exponential_gamma / sc_data_be.X.sum(-1).mean() * sp_data_be.X.sum(-1).mean()
        if self.is_show:
            self.sp_adata_be.write_h5ad(os.path.join(self.out_dir, 'sp_adata.h5ad'))                        
        ray.shutdown()