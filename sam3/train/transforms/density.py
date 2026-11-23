import numpy as np
import torch
from scipy.ndimage import gaussian_filter


class GenerateDensityFromPointsAPI:
    """在所有几何增强和 NormalizeAPI 之后执行。

    此时 Object.point 已归一化到当前图像坐标系。
    每个 query 生成一张 [H_d, W_d]、积分约等于实例数的 density。
    """

    def __init__(self, size=384, sigma=15.0, ref_size=448.0):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.sigma = float(sigma)
        self.ref_size = float(ref_size)

        if len(self.size) != 2 or min(self.size) <= 0:
            raise ValueError("size must contain positive height and width")
        if self.sigma <= 0 or self.ref_size <= 0:
            raise ValueError("sigma and ref_size must be positive")

    def __call__(self, datapoint, **kwargs):
        out_h, out_w = self.size

        for query in datapoint.find_queries:
            image = datapoint.images[query.image_id]
            image_h, image_w = image.data.shape[-2:]

            # 必须按 query 的实例集合取点，不能使用整张图的全部 objects。
            points = []
            for object_id in query.object_ids_output:
                point = image.objects[object_id].point
                if point is None:
                    raise ValueError("Every target object must have a GT point")
                points.append(point.detach().cpu().float().reshape(2))

            density = np.zeros((out_h, out_w), dtype=np.float32)
            num_objects = len(points)

            if num_objects:
                points = torch.stack(points).numpy()

                if not np.isfinite(points).all():
                    raise ValueError("GT points contain NaN or infinity")
                if np.any(points < -1e-6) or np.any(points > 1.0 + 1e-6):
                    raise ValueError(
                        "Expected normalized points; place this transform "
                        "after NormalizeAPI"
                    )

                points = np.clip(points, 0.0, 1.0)
                xs = np.minimum(
                    np.floor(points[:, 0] * out_w).astype(np.int64),
                    out_w - 1,
                )
                ys = np.minimum(
                    np.floor(points[:, 1] * out_h).astype(np.int64),
                    out_h - 1,
                )

                # 多个实例落在同一像素时累加，不能直接赋值为 1。
                np.add.at(density, (ys, xs), 1.0)

                # 按增强后的图像尺寸确定带宽，再映射到 density 网格。
                sigma_image = max(
                    1.0,
                    self.sigma * min(image_h, image_w) / self.ref_size,
                )
                sigma_y = sigma_image * out_h / image_h
                sigma_x = sigma_image * out_w / image_w

                density = gaussian_filter(
                    density,
                    sigma=(sigma_y, sigma_x),
                    mode="reflect",
                )

                mass = float(density.sum(dtype=np.float64))
                if not np.isfinite(mass) or mass <= 0:
                    raise ValueError("Invalid density integral")

                density *= num_objects / mass

            query.density_target = torch.from_numpy(density)

        return datapoint