"""Pixel-level dense counter (PDC)."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class DensityRegressor(nn.Module):
    def __init__(self, counter_dim):
        super().__init__()
        # 1/32 -> 1/16
        self.conv0 = nn.Sequential(nn.Conv2d(counter_dim * 2, counter_dim, 7, padding=3),
                                   nn.ReLU())
        # 1/16 -> 1/8
        self.conv1 = nn.Sequential(nn.Conv2d(counter_dim * 3, counter_dim, 5, padding=2),
                                   nn.ReLU())
        # 1/8 -> 1/4
        self.conv2 = nn.Sequential(nn.Conv2d(counter_dim * 3, counter_dim, 3, padding=1),
                                   nn.ReLU())

        self.up2x = nn.Sequential(
                                nn.Conv2d(counter_dim, counter_dim//2, 3, padding=1),
                                nn.ReLU(),
                                nn.Conv2d(counter_dim//2, counter_dim//4, 1),
                                nn.ReLU(),)
        self.conv3 = nn.Sequential(
                                nn.Conv2d(counter_dim//4, 1, 1),
                                nn.ReLU())
        
        
    def forward(self, features, cnns, img_shape = [384,384]):
        if isinstance(features, torch.Tensor):
            features = [features]

        if len(features) == 1:
            f = features[0]
            features = [F.interpolate(f, size=c.shape[-2:], mode='bilinear')
                        for c in cnns]

        x = torch.cat([features[2], cnns[2]], dim=1)
        x1 = self.conv0(x)
        x = F.interpolate(x1, size = features[1].shape[-2:], mode='bilinear')
        x = torch.cat([x, features[1], cnns[1]], dim=1)

        x2 = self.conv1(x)
        x = F.interpolate(x2, size = features[0].shape[-2:], mode='bilinear')
        x = torch.cat([x, features[0], cnns[0]], dim=1)

        x3 = self.conv2(x)
        
        x = self.up2x(x3)

        x = F.interpolate(x, size = img_shape, mode='bilinear')
        
        x = self.conv3(x)
        
        return x, [x3,x2,x1]


class DensePointRegressionHead(nn.Module):
    def __init__(self, num_features_in, num_anchor_points=4, feature_size=256):
        super().__init__()
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act4 = nn.ReLU()
        self.output = nn.Conv2d(
            feature_size, num_anchor_points * 2, kernel_size=3, padding=1
        )

    def forward(self, x):
        out = self.conv1(x)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.act2(out)
        out = self.output(out)
        out = out.permute(0, 2, 3, 1)
        return out.contiguous().view(out.shape[0], -1, 2)


class DensePointClassificationHead(nn.Module):
    def __init__(
        self,
        num_features_in,
        num_anchor_points=4,
        num_classes=2,
        prior=0.01,
        feature_size=256,
    ):
        super().__init__()
        _ = prior
        self.num_classes = num_classes
        self.num_anchor_points = num_anchor_points
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act4 = nn.ReLU()
        self.output = nn.Conv2d(
            feature_size, num_anchor_points * num_classes, kernel_size=3, padding=1
        )
        self.output_act = nn.Sigmoid()

    def forward(self, x):
        out = self.conv1(x)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.act2(out)
        out = self.output(out)
        out1 = out.permute(0, 2, 3, 1)
        batch_size, width, height, _ = out1.shape
        out2 = out1.view(
            batch_size, width, height, self.num_anchor_points, self.num_classes
        )
        return out2.contiguous().view(x.shape[0], -1, self.num_classes)


def generate_dense_reference_points(stride=16, row=3, line=3):
    row_step = stride / row
    line_step = stride / line
    shift_x = (np.arange(1, line + 1) - 0.5) * line_step - stride / 2
    shift_y = (np.arange(1, row + 1) - 0.5) * row_step - stride / 2
    shift_x, shift_y = np.meshgrid(shift_x, shift_y)
    reference_points = np.vstack((shift_x.ravel(), shift_y.ravel())).transpose()
    return reference_points


def shift_reference_points(shape, stride, reference_points):
    shift_x = (np.arange(0, shape[1]) + 0.5) * stride
    shift_y = (np.arange(0, shape[0]) + 0.5) * stride
    shift_x, shift_y = np.meshgrid(shift_x, shift_y)
    shifts = np.vstack((shift_x.ravel(), shift_y.ravel())).transpose()
    num_reference_points = reference_points.shape[0]
    num_locations = shifts.shape[0]
    all_reference_points = (
        reference_points.reshape((1, num_reference_points, 2))
        + shifts.reshape((1, num_locations, 2)).transpose((1, 0, 2))
    )
    return all_reference_points.reshape((num_locations * num_reference_points, 2))


class DenseReferencePoints(nn.Module):
    def __init__(self, pyramid_levels=None, strides=None, row=3, line=3):
        super().__init__()
        self.pyramid_levels = [3, 4, 5, 6, 7] if pyramid_levels is None else pyramid_levels
        self.strides = (
            [2**x for x in self.pyramid_levels] if strides is None else strides
        )
        self.row = row
        self.line = line

    def forward(self, image_batch):
        image_shape = np.array(image_batch.shape[2:])
        image_shapes = [(image_shape + stride - 1) // stride for stride in self.strides]
        all_reference_points = np.zeros((0, 2), dtype=np.float32)
        for idx, stride in enumerate(self.strides):
            reference_points = generate_dense_reference_points(
                stride, row=self.row, line=self.line
            )
            shifted_reference_points = shift_reference_points(
                image_shapes[idx], stride, reference_points
            )
            all_reference_points = np.append(
                all_reference_points, shifted_reference_points, axis=0
            )
        all_reference_points = np.expand_dims(all_reference_points, axis=0)
        return torch.from_numpy(all_reference_points).to(
            device=image_batch.device, dtype=image_batch.dtype
        )


class PixelLevelDenseCounter(nn.Module):
    def __init__(
        self,
        row=2,
        line=2,
        stride=7,
        density_scale=60.0,
    ):
        super().__init__()
        self.row = row
        self.line = line
        self.stride = stride
        num_reference_points = row * line
        self.regression = DensePointRegressionHead(
            num_features_in=256, num_anchor_points=num_reference_points
        )
        self.classification = DensePointClassificationHead(
            num_features_in=256,
            num_classes=2,
            num_anchor_points=num_reference_points,
        )
        self.reference_points = DenseReferencePoints(strides=[stride], row=row, line=line)


    def forward(self, out, image_batch):

        pixel_embed = out["pixel_embed"]

        batch_size = pixel_embed.shape[0]
        regression = self.regression(pixel_embed) * 100.0
        classification = self.classification(pixel_embed)
        reference_points = self.reference_points(image_batch).repeat(batch_size, 1, 1)
        output_coord = regression + reference_points
        image_size = image_batch.new_tensor(image_batch.shape[-2:]).view(1, 2).repeat(
            batch_size, 1
        )

        outputs = {
            "pred_logits": classification,
            "pred_points": output_coord,
            "pred_features": pixel_embed,
            "input_image_size": image_size,
        }
        return outputs
    
PointOffsetHead = DensePointRegressionHead
ForegroundClassificationHead = DensePointClassificationHead


__all__ = [
    "DensePointRegressionHead",
    "PointOffsetHead",
    "DensePointClassificationHead",
    "ForegroundClassificationHead",
    "DenseReferencePoints",
    "PixelLevelDenseCounter",
    "generate_dense_reference_points",
    "shift_reference_points",
]
