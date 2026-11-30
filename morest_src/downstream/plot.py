import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize

###########按照单细胞的位置，把单细胞画到病理学图像上
def plot_cells_on_image(
    adata,
    image,                      # str 路径(支持 tif/png/jpg) 或 numpy array
    x_col="x",
    y_col="y",
    cell_type_col="cell_type",
    palette=None,               # dict: {cell_type: color}; None 则自动生成
    point_size=3,
    alpha=0.8,
    show_legend=True,
    legend_max_items=30,        # 类型太多时限制图例数量
    flip_y=False,               # 如果点上下颠倒，改成 True
    bg_alpha=1.0,               # ✅ 背景图片透明度(0~1)
    ax=None,
    figsize=(10, 10),
    title=None,
    save_path=None,
):

    """
    Function:
        Overlay cell scatter points on a background tissue image (HE/IF/any tif/png/jpg).
        Cell coordinates are taken from (x_col, y_col) in adata.obs, and colors are assigned
        according to cell_type_col. Supports a custom color palette, optional y-axis flipping,
        legend control, and saving the figure. Returns (fig, ax, used_palette) so you can
        further annotate the same plot.

    Args:
        adata: AnnData
            An AnnData object containing cell metadata. Requires at least three columns
            in adata.obs: x_col, y_col, and cell_type_col.
        image: str | numpy.ndarray
            Background image. Can be a file path (supports .tif/.tiff/.png/.jpg, etc.) or
            a NumPy array with shape (H, W[, C]).
        x_col: str
            Column name in adata.obs used as x coordinates. Default: "x".
        y_col: str
            Column name in adata.obs used as y coordinates. Default: "y".
        cell_type_col: str
            Column name in adata.obs used as cell types for coloring. Default: "cell_type".
        palette: dict | None
            Mapping from cell type to color: {cell_type: color}.
            - If None, a palette is automatically generated using matplotlib's "tab20"
            (colors will cycle when there are many types).
            - Colors can be in formats supported by matplotlib, e.g. "#RRGGBB" or (r, g, b, a).
        point_size: float | int
            Marker size (passed to plt.scatter as s). Default: 3.
        alpha: float
            Marker transparency (0~1). Default: 0.8.
        show_legend: bool
            Whether to show the legend. Default: True.
        legend_max_items: int
            Maximum number of categories to display in the legend (to avoid an oversized legend).
            Default: 30.
        flip_y: bool
            Whether to flip the y coordinates (y -> H - y), useful when points appear vertically
            inverted. Default: False.
        bg_alpha: float
            Background image transparency (0~1). Default: 1.0.
            Lower values make the background lighter and help emphasize the points.
        ax: matplotlib.axes.Axes | None
            If provided, draw on this axes; otherwise, create a new figure/axes.
        figsize: tuple
            Figure size when creating a new figure. Default: (10, 10).
        title: str | None
            Figure title. If None, no title is shown.
        save_path: str | None
            If not None, save the figure to this path (dpi=300, bbox_inches="tight").

    Returns:
        fig: matplotlib.figure.Figure
            The figure object.
        ax: matplotlib.axes.Axes
            The axes object (with the background image and scatter points drawn).
        palette: dict
            The final palette actually used (auto-generated or user-provided), which is useful
            for reusing consistent colors across plots.
    """
        
    
    # --- 读图 ---
    if isinstance(image, str):
        img_path = image.lower()
        if img_path.endswith((".tif", ".tiff")):
            import tifffile as tiff
            img = tiff.imread(image)
        else:
            from PIL import Image
            img = np.array(Image.open(image))
    else:
        img = np.asarray(image)

    H, W = img.shape[:2]

    # --- 取数据 ---
    obs = adata.obs
    x = obs[x_col].to_numpy()
    y = obs[y_col].to_numpy()
    ct = obs[cell_type_col].astype(str)

    if flip_y:
        y = H - y

    # --- palette：没给就自动生成 ---
    if palette is None:
        uniq = ct.unique().tolist()
        cmap = plt.get_cmap("tab20")
        palette = {k: cmap(i % cmap.N) for i, k in enumerate(uniq)}

    # 映射颜色；不在 palette 的类型给一个兜底颜色
    colors = ct.map(palette).fillna("#000000").to_numpy()

    # --- 画图 ---
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # 让坐标系按“像素坐标”对齐（左上角(0,0)，y向下）
    extent = [0, W, H, 0]
    ax.imshow(img, extent=extent, alpha=bg_alpha)  # ✅ 背景透明度
    ax.scatter(x, y, s=point_size, c=colors, alpha=alpha, linewidths=0)
    ax.set_axis_off()
    if title is not None:
        ax.set_title(title)

    # --- 图例 ---
    if show_legend:
        present = [k for k in palette.keys() if (ct == k).any()]
        if len(present) > legend_max_items:
            present = present[:legend_max_items]
        handles = [mpatches.Patch(color=palette[k], label=k) for k in present]
        ax.legend(
            handles=handles,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            frameon=True,
            fontsize=9,
        )

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax, palette


##############把spot得圆圈位置画在病理学图像上，用细胞数量或者umi值作为颜色深浅

def plot_spot_circles_on_image(
    adata,
    image,                  # str: tif/png/jpg 路径 或 np.ndarray
    x_col="x",
    y_col="y",
    value_col="cell_count", # "cell_count" or "umi_sum"
    radius_um=27.5,         # spot 半径(um)
    um_per_px=None,         # ✅ 1 pixel 等于多少 um
    px_per_um=None,         # ✅ 1 um 等于多少 pixel（二选一）
    bg_alpha=1.0,           # 背景透明度
    circle_alpha=0.65,      # 圆填充透明度
    cmap="viridis",         # 颜色映射（深浅）
    vmin=None,
    vmax=None,
    log1p=False,            # 对 value 做 log1p 让对比更明显
    edgecolor="black",       # "none" / "white" / "black" ...
    linewidth=0.0,
    flip_y=False,           # 若点上下颠倒，True
    show_colorbar=True,
    ax=None,
    figsize=(10, 10),
    title=None,
    save_path=None,
):

    """
    Function:
        Draw Visium-style spot circles on top of a background image. Circle centers are taken
        from adata.obs[x_col, y_col] in pixel coordinates. The physical spot radius (radius_um, in µm)
        is converted to pixels using either um_per_px (µm per pixel) or px_per_um (pixels per µm).
        Circle fill intensity is determined by adata.obs[value_col]. Returns (fig, ax, collection).

    Args:
        adata: AnnData
            An AnnData object whose .obs contains spot metadata, including x/y coordinates and
            the values used for coloring.
        image: str | numpy.ndarray
            Background image. Can be a file path (supports .tif/.tiff/.png/.jpg, etc.) or a
            NumPy array with shape (H, W[, C]).
        x_col: str
            Column name in adata.obs used as x coordinates (pixel units). Default: "x".
        y_col: str
            Column name in adata.obs used as y coordinates (pixel units). Default: "y".
        value_col: str
            Column name in adata.obs used to color the circles, e.g., "cell_count" or "umi_sum".
            Default: "cell_count".
        radius_um: float
            Spot radius in micrometers (µm). Default: 27.5.
        um_per_px: float | None
            Micrometers per pixel (µm/px). Provide this OR px_per_um. Default: None.
        px_per_um: float | None
            Pixels per micrometer (px/µm). Provide this OR um_per_px. Default: None.
        bg_alpha: float
            Background image transparency (0~1). Default: 1.0.
        circle_alpha: float
            Circle fill transparency (0~1). Default: 0.65.
        cmap: str | matplotlib colormap
            Colormap used for circle fill values. Default: "viridis".
        vmin: float | None
            Lower bound for color normalization. If None, uses nanmin(vals). Default: None.
        vmax: float | None
            Upper bound for color normalization. If None, uses nanmax(vals). Default: None.
        log1p: bool
            Whether to apply np.log1p to the values before coloring, to increase visual contrast.
            Default: False.
        edgecolor: str
            Circle edge color (e.g., "none", "white", "black"). Default: "black".
        linewidth: float
            Circle edge line width. Default: 0.0.
        flip_y: bool
            Whether to flip the y coordinates (y -> H - y), useful when circles appear vertically
            inverted. Default: False.
        show_colorbar: bool
            Whether to display a colorbar. Default: True.
        ax: matplotlib.axes.Axes | None
            If provided, draw on this axes; otherwise, create a new figure/axes.
        figsize: tuple
            Figure size when creating a new figure. Default: (10, 10).
        title: str | None
            Figure title. If None, no title is shown.
        save_path: str | None
            If not None, save the figure to this path (dpi=300, bbox_inches="tight").

    Returns:
        fig: matplotlib.figure.Figure
            The figure object.
        ax: matplotlib.axes.Axes
            The axes object (with the background image and spot circles drawn).
        collection: matplotlib.collections.PatchCollection
            The PatchCollection containing all circles; useful for further customization and for
            attaching a colorbar.
    """


    # ---- 读取背景图 ----
    if isinstance(image, str):
        p = image.lower()
        if p.endswith((".tif", ".tiff")):
            import tifffile as tiff
            img = tiff.imread(image)
        else:
            from PIL import Image
            img = np.array(Image.open(image))
    else:
        img = np.asarray(image)

    H, W = img.shape[:2]

    # ---- um <-> px 换算 ----
    if um_per_px is None and px_per_um is None:
        raise ValueError("请提供 um_per_px 或 px_per_um（二选一）。")

    if um_per_px is not None:
        radius_px = float(radius_um) / float(um_per_px)
    else:
        radius_px = float(radius_um) * float(px_per_um)

    # ---- 取坐标与数值 ----
    obs = adata.obs
    x = obs[x_col].to_numpy(dtype=float)
    y = obs[y_col].to_numpy(dtype=float)
    vals = obs[value_col].to_numpy(dtype=float)

    if log1p:
        vals = np.log1p(vals)

    if flip_y:
        y = H - y

    # ---- 画图 ----
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    extent = [0, W, H, 0]  # 像素坐标系：左上(0,0)，y向下
    ax.imshow(img, extent=extent, alpha=bg_alpha)

    # circles -> PatchCollection（更快）
    patches = [Circle((xi, yi), radius_px) for xi, yi in zip(x, y)]

    # 颜色归一化
    if vmin is None:
        vmin = np.nanmin(vals)
    if vmax is None:
        vmax = np.nanmax(vals)
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)

    collection = PatchCollection(
        patches,
        cmap=cmap,
        norm=norm,
        alpha=circle_alpha,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    collection.set_array(vals)
    ax.add_collection(collection)

    ax.set_axis_off()
    if title is not None:
        ax.set_title(title)

    if show_colorbar:
        cbar = fig.colorbar(collection, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label(f"{value_col}" + (" (log1p)" if log1p else ""))

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax, collection