import numpy as np
import torch
import torch.nn.functional as F


rng = np.random.RandomState(234)

########################################################################################################################
# ray batch sampling
########################################################################################################################


def parse_camera(params):
    H = params[:, 0]
    W = params[:, 1]
    intrinsics = params[:, 2:18].reshape((-1, 4, 4))
    c2w = params[:, 18:34].reshape((-1, 4, 4))
    return W, H, intrinsics, c2w


def dilate_img(img, kernel_size=20):
    import cv2

    assert img.dtype == np.uint8
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilation = cv2.dilate(img / 255, kernel, iterations=1) * 255
    return dilation


class RaySamplerSingleImage(object):
    def __init__(self, data, device, resize_factor=1, render_stride=1):
        super().__init__()
        self.render_stride = render_stride
        self.rgb = data["rgb"] if "rgb" in data.keys() else None
        self.camera = data["camera"]
        self.rgb_path = data["rgb_path"]
        self.depth_range = data["depth_range"]
        self.device = device
        W, H, self.intrinsics, self.c2w_mat = parse_camera(self.camera)
        self.batch_size = len(self.camera)

        self.H = int(H[0])
        self.W = int(W[0])

        # half-resolution output
        if resize_factor != 1:
            self.W = int(self.W * resize_factor)
            self.H = int(self.H * resize_factor)
            self.intrinsics[:, :2, :3] *= resize_factor
            if self.rgb is not None:
                self.rgb = F.interpolate(
                    self.rgb.permute(0, 3, 1, 2), scale_factor=resize_factor
                ).permute(0, 2, 3, 1)

        self.rays_o, self.rays_d = self.get_rays_single_image(
            self.H, self.W, self.intrinsics, self.c2w_mat
        )
        if self.rgb is not None:
            self.rgb = self.rgb.reshape(-1, 3)

        if "src_rgbs" in data.keys():
            self.src_rgbs = data["src_rgbs"]
        else:
            self.src_rgbs = None
        if "src_cameras" in data.keys():
            self.src_cameras = data["src_cameras"]
        else:
            self.src_cameras = None

    def get_rays_single_image(self, H, W, intrinsics, c2w):
        """
        :param H: image height
        :param W: image width
        :param intrinsics: 4 by 4 intrinsic matrix
        :param c2w: 4 by 4 camera to world extrinsic matrix
        :return:
        """
        u, v = np.meshgrid(
            np.arange(W)[:: self.render_stride], np.arange(H)[:: self.render_stride]
        )
        u = u.reshape(-1).astype(dtype=np.float32)  # + 0.5    # add half pixel
        v = v.reshape(-1).astype(dtype=np.float32)  # + 0.5
        pixels = np.stack((u, v, np.ones_like(u)), axis=0)  # (3, H*W)
        pixels = torch.from_numpy(pixels)
        batched_pixels = pixels.unsqueeze(0).repeat(self.batch_size, 1, 1)

        rays_d = (
            c2w[:, :3, :3].bmm(torch.inverse(intrinsics[:, :3, :3])).bmm(batched_pixels)
        ).transpose(1, 2)
        rays_d = rays_d.reshape(-1, 3)
        rays_o = (
            c2w[:, :3, 3].unsqueeze(1).repeat(1, rays_d.shape[0], 1).reshape(-1, 3)
        )  # B x HW x 3
        return rays_o, rays_d

    def get_all(self):
        ret = {
            "ray_o": self.rays_o.cuda(),
            "ray_d": self.rays_d.cuda(),
            "depth_range": self.depth_range.cuda(),
            "camera": self.camera.cuda(),
            "rgb": self.rgb.cuda() if self.rgb is not None else None,
            "src_rgbs": self.src_rgbs.cuda() if self.src_rgbs is not None else None,
            "src_cameras": self.src_cameras.cuda() if self.src_cameras is not None else None,
        }
        return ret

    def sample_random_pixel(self, N_rand, sample_mode, center_ratio=0.8):
        if sample_mode == "center":
            border_H = int(self.H * (1 - center_ratio) / 2.0)
            border_W = int(self.W * (1 - center_ratio) / 2.0)

            # pixel coordinates
            u, v = np.meshgrid(
                np.arange(border_H, self.H - border_H), np.arange(border_W, self.W - border_W)
            )
            u = u.reshape(-1)
            v = v.reshape(-1)

            select_inds = rng.choice(u.shape[0], size=(N_rand,), replace=False)
            select_inds = v[select_inds] + self.W * u[select_inds]

        elif sample_mode == "uniform":
            # Random from one image
            select_inds = rng.choice(self.H * self.W, size=(N_rand,), replace=False)
        else:
            raise Exception("unknown sample mode!")

        return select_inds

    def random_sample(self, N_rand, sample_mode, center_ratio=0.8):
        """
        :param N_rand: number of rays to be casted
        :return:
        """

        select_inds = self.sample_random_pixel(N_rand, sample_mode, center_ratio)

        rays_o = self.rays_o[select_inds]
        rays_d = self.rays_d[select_inds]

        if self.rgb is not None:
            rgb = self.rgb[select_inds]
        else:
            rgb = None

        ret = {
            "ray_o": rays_o.cuda(),
            "ray_d": rays_d.cuda(),
            "camera": self.camera.cuda(),
            "depth_range": self.depth_range.cuda(),
            "rgb": rgb.cuda() if rgb is not None else None,
            "src_rgbs": self.src_rgbs.cuda() if self.src_rgbs is not None else None,
            "src_cameras": self.src_cameras.cuda() if self.src_cameras is not None else None,
            "selected_inds": select_inds,
        }
        return ret
    
    # Sample patch nhằm giải quyết phần đánh loss patch 
    def patch_sample(self, N_rand, patch_size=16, dilation=1, sample_mode='random', center_ratio=0.8):
        """
        Lấy mẫu nhiều patch với tùy chọn tập trung vào trung tâm ảnh.
        :param N_rand: Tổng số pixel mong muốn.
        :param patch_size: Kích thước cạnh patch.
        :param dilation: Độ giãn cách giữa các pixel trong patch (thường = 1 cho VGG/LPIPS).
        :param sample_mode: 'random' hoặc 'center'.
        :param center_ratio: Tỉ lệ vùng trung tâm (0.0 -> 1.0).
        """
        pixels_per_patch = patch_size * patch_size
        num_patches = max(1, N_rand // pixels_per_patch)
        
        patch_stride = (patch_size - 1) * dilation + 1
        
        # 1. Xác định giới hạn vùng chọn top-left (H_min, H_max, W_min, W_max)
        if sample_mode == 'center':
            # Tính toán offset để đưa vùng chọn vào giữa
            h_margin = int(self.H * (1 - center_ratio) / 2)
            w_margin = int(self.W * (1 - center_ratio) / 2)
            
            low_h, high_h = h_margin, self.H - h_margin - patch_stride
            low_w, high_w = w_margin, self.W - w_margin - patch_stride
        else:
            # Chế độ random toàn bộ ảnh
            low_h, high_h = 0, self.H - patch_stride
            low_w, high_w = 0, self.W - patch_stride

        # Kiểm tra an toàn nếu patch quá lớn hoặc center_ratio quá nhỏ
        if high_h <= low_h or high_w <= low_w:
            low_h, high_h = 0, max(1, self.H - patch_stride)
            low_w, high_w = 0, max(1, self.W - patch_stride)

        all_select_inds = []

        # 2. Thực hiện lấy mẫu các patch
        for _ in range(num_patches):
            top = np.random.randint(low_h, high_h)
            left = np.random.randint(low_w, high_w)

            # Tạo lưới tọa độ cho patch
            v_range = torch.arange(top, top + patch_size * dilation, dilation)
            u_range = torch.arange(left, left + patch_size * dilation, dilation)
            
            grid_v, grid_u = torch.meshgrid(v_range, u_range, indexing='ij')
            
            inds = grid_v.reshape(-1) * self.W + grid_u.reshape(-1)
            all_select_inds.append(inds)

        select_inds = torch.cat(all_select_inds, dim=0).long()
        select_inds = torch.unique(select_inds)
        # 3. Trích xuất dữ liệu
        # (Giữ nguyên phần còn lại của hàm giống như trên)
        ret = {
            "ray_o": self.rays_o[select_inds].cuda(),
            "ray_d": self.rays_d[select_inds].cuda(),
            "camera": self.camera.cuda(),
            "depth_range": self.depth_range.cuda(),
            "rgb": self.rgb[select_inds].cuda() if self.rgb is not None else None,
            "src_rgbs": self.src_rgbs.cuda() if self.src_rgbs is not None else None,
            "src_cameras": self.src_cameras.cuda() if self.src_cameras is not None else None,
            "selected_inds": select_inds,
            "patch_size": patch_size,
            "num_patches": num_patches
        }
        return ret

    
    def concat_sample(self, batch_patch, batch_rand):

        # Lưu ý: Chúng ta ghép theo dim=0 (dọc theo số lượng tia ray)
        ret = {
            "ray_o": torch.cat([batch_patch["ray_o"], batch_rand["ray_o"]], dim=0),
            "ray_d": torch.cat([batch_patch["ray_d"], batch_rand["ray_d"]], dim=0),
            "camera": batch_patch["camera"], # Camera giống nhau cho cùng một image
            "depth_range": batch_patch["depth_range"],
            "rgb": torch.cat([batch_patch["rgb"], batch_rand["rgb"]], dim=0) if batch_patch["rgb"] is not None else None,
            "src_rgbs": batch_patch["src_rgbs"],
            "src_cameras": batch_patch["src_cameras"],
            "selected_inds": np.concatenate([batch_patch["selected_inds"], batch_rand["selected_inds"]]),
            # Lưu lại thông tin để tách ra đánh loss sau này
            "patch_size": batch_patch['patch_size'],
            "N_patch_rays": batch_patch['patch_size'] * batch_patch['patch_size'],
        }
        return ret