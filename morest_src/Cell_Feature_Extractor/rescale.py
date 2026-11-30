import argparse
import os
from time import time
import scanpy as sc
from skimage.transform import rescale
import numpy as np
import pandas as pd

from .utils import (
        load_image, save_image, read_string, write_string, load_pixel_size_raw,load_radius_raw,
        load_tsv, save_tsv)


def get_image_filename(prefix):
    file_exists = False
    for suffix in ['.jpg', '.png', '.tiff', '.tif']:
        filename = prefix + suffix
        if os.path.exists(filename):
            file_exists = True
            break
    if not file_exists:
        raise FileNotFoundError('Image not found')
    return filename


# def rescale_image(img, scale):
#     if img.ndim == 2:
#         img = rescale(img, scale, preserve_range=True)
#     elif img.ndim == 3:
#         channels = img.transpose(2, 0, 1)
#         channels = [rescale_image(c, scale) for c in channels]
#         img = np.stack(channels, -1)
#     else:
#         raise ValueError('Unrecognized image ndim')
#     return img


def rescale_image(img, scale):
    if img.ndim == 2:
        scale = [scale, scale]
    elif img.ndim == 3:
        scale = [scale, scale, 1]
    else:
        raise ValueError('Unrecognized image ndim')
    img = rescale(img, scale, preserve_range=True)
    return img


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=str)
    parser.add_argument('--image', action='store_true')
    parser.add_argument('--mask', action='store_true')
    parser.add_argument('--locs', action='store_true')
    parser.add_argument('--radius', action='store_true')
    args = parser.parse_args()
    return args


def main():

    args = get_args()
    
    pixel_size_raw = load_pixel_size_raw(args.prefix+f'adata.h5ad')
    # pixel_size_raw = float(read_string(args.prefix+'pixel-size-raw.txt'))
    pixel_size = float(read_string(args.prefix+'pixel-size.txt'))
    scale = pixel_size_raw / pixel_size

    if args.image:
        # img = load_image(get_image_filename(args.prefix+'he-raw'))
        img = load_image(get_image_filename(args.prefix+'image'))
        img = img.astype(np.float32)
        print(f'Rescaling image (scale: {scale:.3f})...')
        t0 = time()
        img = rescale_image(img, scale)
        print(int(time() - t0), 'sec')
        img = img.astype(np.uint8)
        save_image(img, args.prefix+'he-scaled.jpg')
        # save_image(img, args.prefix+f'{args.filename}_image_scaled.jpg')

    if args.mask:
        mask = load_image(args.prefix+'mask-raw.png')
        mask = mask > 0
        if mask.ndim == 3:
            mask = mask.any(2)
        print(f'Rescaling mask (scale: {scale:.3f})...')
        t0 = time()
        mask = rescale_image(mask.astype(np.float32), scale)
        print(int(time() - t0))
        mask = mask > 0.5
        save_image(mask, args.prefix+'mask-scaled.png')

    if args.locs:
        # locs = load_tsv(args.prefix+'locs-raw.tsv')
        # locs = locs * scale
        
        locs = sc.read_h5ad(args.prefix+'adata.h5ad').uns['cell_locations']
        locs[['x', 'y']] = locs[['x', 'y']] * scale
        locs[['x', 'y']] = locs[['x', 'y']].round().astype(int)
        
        # adata = sc.read_h5ad(args.prefix+f'{args.filename}_spatial_ns.h5ad')
        # locs = adata.obsm['spatial']
        # locs = locs * scale
        # locs = locs.round().astype(int)
        # locs = pd.DataFrame(locs, columns=['x','y'])
        # locs['cell_index'] = adata.obs['cell_id'].to_list()
        save_tsv(locs, args.prefix+'locs.tsv')

    if args.radius:
        # radius = float(read_string(args.prefix+'radius-raw.txt'))
        radius = load_radius_raw(args.prefix+f'{args.filename}_spatial.h5ad')
        radius = radius * scale
        radius = np.round(radius).astype(int)
        write_string(radius, args.prefix+'radius.txt')


def scale_image_and_locations(image_fp, h5ad, scale_image:bool, scale_locations:bool, pixel_size_raw:any=None, pixel_size:float=0.5):
    if pixel_size_raw is None:
        pixel_size_raw = load_pixel_size_raw(h5ad)

    pixel_size = pixel_size
    scale = pixel_size_raw / pixel_size

    if scale_image:
        img = load_image(image_fp)
        img = img.astype(np.float32)
        print(f'Rescaling image (scale: {scale:.3f})...')
        t0 = time()
        img = rescale_image(img, scale)
        print(int(time() - t0), 'sec')
        img = img.astype(np.uint8)
        
        # rescale_image_fp = os.path.join(output_dir, 'he-scaled.jpg')
        # save_image(img, rescale_image_fp)
        
    if scale_locations:
        
        locs = h5ad.uns['cell_locations'].copy(deep=True)
        locs[['x', 'y']] = locs[['x', 'y']] * scale
        locs[['x', 'y']] = locs[['x', 'y']].round().astype(int)
        
        # rescale_locs_fp = os.path.join(output_dir, 'locs.tsv')
        # save_tsv(locs, rescale_locs_fp)
    
    return img,  locs

if __name__ == '__main__':
    main()
