import itertools
from PIL import Image
import pickle
import os
import scanpy as sc

import numpy as np
import pandas as pd
import yaml


Image.MAX_IMAGE_PIXELS = None

def load_pixel_size_raw(h5ad):
    annData = h5ad
    key = list(annData.uns['spatial'].keys())[0]
    tissue_hires_scalef = annData.uns['spatial'][key]['scalefactors']['tissue_hires_scalef']
    return 8000 / 2000 * tissue_hires_scalef

def load_radius_raw(h5ad_fp):
    annData = sc.read_h5ad(h5ad_fp)
    key = list(annData.uns['spatial'].keys())[0]
    spot_diameter_fullres = annData.uns['spatial'][key]['scalefactors']['spot_diameter_fullres']
    return spot_diameter_fullres * 0.5

def mkdir(path):
    dirname = os.path.dirname(path)
    if dirname != '':
        os.makedirs(dirname, exist_ok=True)


def load_image(filename, verbose=True):
    img = Image.open(filename)
    img = np.array(img)
    if img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]  # remove alpha channel
    if verbose:
        print(f'Image loaded from {filename}')
    return img


def load_mask(filename, verbose=True):
    mask = load_image(filename, verbose=verbose)
    mask = mask > 0
    if mask.ndim == 3:
        mask = mask.any(2)
    return mask


def save_image(img, filename):
    mkdir(filename)
    Image.fromarray(img).save(filename)
    print(filename)


def read_lines(filename):
    with open(filename, 'r') as file:
        lines = [line.rstrip() for line in file]
    return lines


def read_string(filename):
    return read_lines(filename)[0]


def write_lines(strings, filename):
    mkdir(filename)
    with open(filename, 'w') as file:
        for s in strings:
            file.write(f'{s}\n')
    print(filename)


def write_string(string, filename):
    return write_lines([string], filename)


def save_pickle(x, filename):
    mkdir(filename)
    with open(filename, 'wb') as file:
        pickle.dump(x, file)
    print(filename)


def load_pickle(filename, verbose=True):
    with open(filename, 'rb') as file:
        x = pickle.load(file)
    if verbose:
        print(f'Pickle loaded from {filename}')
    return x


def load_tsv(filename, index=True):
    if index:
        index_col = 0
    else:
        index_col = None
    df = pd.read_csv(filename, sep='\t', header=0, index_col=index_col)
    print(f'Dataframe loaded from {filename}')
    return df


def save_tsv(x, filename, **kwargs):
    mkdir(filename)
    if 'sep' not in kwargs.keys():
        kwargs['sep'] = '\t'
    x.to_csv(filename, **kwargs)
    print(filename)


def load_yaml(filename, verbose=False):
    with open(filename, 'r') as file:
        content = yaml.safe_load(file)
    if verbose:
        print(f'YAML loaded from {filename}')
    return content


def save_yaml(filename, content):
    with open(filename, 'w') as file:
        yaml.dump(content, file)
    print(file)


def join(x):
    return list(itertools.chain.from_iterable(x))


def get_most_frequent(x):
    # return the most frequent element in array
    uniqs, counts = np.unique(x, return_counts=True)
    return uniqs[counts.argmax()]


def sort_labels(labels, descending=True):
    labels = labels.copy()
    isin = labels >= 0
    labels_uniq, labels[isin], counts = np.unique(
            labels[isin], return_inverse=True, return_counts=True)
    c = counts
    if descending:
        c = c * (-1)
    order = c.argsort()
    rank = order.argsort()
    labels[isin] = rank[labels[isin]]
    return labels, labels_uniq[order]

def convert_df(locations, embeddings, cell_id_column='cell_index'):
    
    locs_o = locations
    locs = locs_o[['x','y']].astype(float)
    locs = np.stack([locs['y'], locs['x']], -1)
    locs /= 16
    locs = locs.round().astype(int)

    # with open(embed, 'rb') as f:
    #     feats = pickle.load(f)

    def gen_df(feat_type='cls', cell_id_column='cell_index'):
        tmp = []
        for i in range(len(locs)):
            vs = []
            for j in range(len(embeddings[feat_type])):
                v = embeddings[feat_type][j][locs[i][0], locs[i][1]]
                vs.append(v)

            idd = locs_o[cell_id_column][i]

            tmp.append([idd] + vs)

        df = pd.DataFrame(tmp, columns=[cell_id_column]+[f'embed_{i+1}' for i in range(len(embeddings[feat_type]))])

        # df.to_csv(prefix+f'embeddings_{feat_type}.csv', index=False)
        
        return df
    
    cls_df = gen_df('cls', cell_id_column)
    sub_df = gen_df('sub', cell_id_column)
    rgb_df = gen_df('rgb', cell_id_column)
    
    return cls_df, sub_df, rgb_df