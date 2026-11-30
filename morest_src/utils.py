import os
import json
import functools
import builtins
import logging

class PrintController:
    """打印控制器装饰器"""
    def __init__(self, func):
        functools.update_wrapper(self, func)
        self.func = func
        self._print_enabled = True
        self._original_print = builtins.print
    
    def __call__(self, *args, **kwargs):
        # 临时替换print函数
        if not self._print_enabled:
            builtins.print = lambda *args, **kwargs: None
        
        try:
            result = self.func(*args, **kwargs)
        finally:
            # 总是恢复原始print
            builtins.print = self._original_print
        
        return result
    
    def _silent_print(self, *args, **kwargs):
        """静默的print函数 - 什么都不做"""
        pass
    
    @property
    def print_enabled(self):
        return self._print_enabled
    
    @print_enabled.setter
    def print_enabled(self, value):
        self._print_enabled = value
    
    def enable_print(self):
        """启用print"""
        self._print_enabled = True
        # logging.getLogger().setLevel(logging.INFO)
        
    def disable_print(self):
        """禁用print"""
        self._print_enabled = False
        # logging.getLogger().setLevel(logging.WARNING)
        # logging.disable(logging.CRITICAL)
        
def save_params(output_path,params):
    with open(os.path.join(output_path, "params.json"), 'w') as f:
        f.write('{\n')
        num_items = len(params)
        for i, (key, value) in enumerate(params.items()):
            if isinstance(value, list):
                f.write(f'    "{key}": {json.dumps(value)}')
            else:
                f.write(f'    "{key}": {json.dumps(value)}')
            if i < num_items - 1:
                f.write(',\n')
            else:
                f.write('\n')
        f.write('}\n')
        
def general_params(data_name, params_path, params_cfe, params_AE, params_cluster, params_CTI, params_dec, params_int):
    total_path = params_path['total_path']
    output_dir = params_path['output_dir']
    output_name = params_path['output_name']
    
    data_dir = os.path.join(total_path, data_name)
    sp_data_path = os.path.join(data_dir,'sp_adata.h5ad')
    sp_data_ns_path = os.path.join(data_dir,'sp_adata_ns.h5ad')
    sc_adata_path = os.path.join(data_dir,'sc_adata.h5ad')
    image_fp = os.path.join(data_dir,'pic.tif')

    cfe_output_dir = os.path.join(output_dir, data_name, output_name, "cfe")
    AE_output_dir = os.path.join(output_dir, data_name, output_name, "AE")
    cluster_output_dir = os.path.join(output_dir, data_name, output_name, "cluster")
    CTI_output_dir = os.path.join(output_dir, data_name, output_name)
    gene_dec_output_path = os.path.join(output_dir, data_name, output_name, "dec_decon")
    inter_output_path = os.path.join(output_dir, data_name, output_name, f"final_singlecell")
    
    params_path['data_name'] = data_name
    params_path['data_dir'] = data_dir
    params_path['sp_data_path'] = sp_data_path
    params_path['sp_data_ns_path'] = sp_data_ns_path
    params_path['sc_adata_path'] = sc_adata_path
    params_path['image_fp'] = image_fp

    params_cfe['he_name'] = data_name
    params_cfe['output_dir'] = cfe_output_dir
    params_AE['output_dir'] = AE_output_dir
    params_cluster['output_dir'] = cluster_output_dir
    params_CTI['output_dir'] = CTI_output_dir
    params_dec['output_path'] = gene_dec_output_path
    params_int['output_path'] = inter_output_path
    return params_path, params_cfe, params_AE, params_cluster, params_CTI, params_dec, params_int