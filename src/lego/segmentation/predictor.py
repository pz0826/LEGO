import numpy as np
import torch
from PIL import Image
import dataclasses
from typing import Any, Dict, List, Optional, Tuple, Literal

@dataclasses.dataclass
class SamPredictorConfig:
    """
    Configuration for the SAM predictor.
    """
    # Model select
    model_select: Literal["sam1", "sam2"] = "sam2"
    model_type: str = "vit_h" # (for SAM1)
    model_config: str = "sam2_hiera_l.yaml" # (for SAM2)
    ckpt_path: str = "checkpoints/sam2_hiera_large.pt"
    
    # Model parameters
    points_per_side: Optional[int] = 32
    points_per_batch: int = 64
    
    min_mask_region_area: int = 100
    
    mask_segment_thresh: float = 0.0 # [-32, 32] for binarizing the mask logits
    mask_pred_iou_thresh: float = 0.8 # [0,1] used to filter masks by pred iou
    box_IoU_nms_thresh: float = 0.5 # used in nms to filter duplicate masks 
    crop_box_IoU_nms_thresh: float = 0.7 # used in nms to filter duplicate masks in different crops
    mask_stability_score_thresh: float = 0.9 # [0,1] used to filter masks by the chages under the change of offset 
    
    multimask_output: bool = True   # for autogenerator in SAM1, default True 
                                    # for SAM2 is adaptive but recommend to set it to True
    crop_n_layers: int = 0 # if > 0, SAM will also generate masks in the (2**i)*2 image crops
    crop_n_points_downscale_factor: int = 1 # the downscale factor of the point density per edge in the crops
    use_m2m: bool = False # (for SAM2)
    
    
class SAMPredictor:
    """
    A class to predict masks using the Segment Anything Model (SAM).
    """
    
    def __init__(self, config: SamPredictorConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model()
        self.generator = self._build_generator()
        
    def _build_model(self):
        """
        Build the SAM model based on the configuration.
        """
        # Load the model based on the config
        if self.config.model_select == "sam2":
            try:
                from sam2.build_sam import build_sam2
            except ImportError as e:
                raise ImportError("The 'sam2' module is not found in the environment. Please ensure it is installed.") from e
            
            # use bfloat16 for the entire notebook
            torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
            
            # use tf32 for Ampere GPUs
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            
            # build model
            model = build_sam2(self.config.model_config, self.config.ckpt_path, device="cuda")
            
        elif self.config.model_select == "sam1":
            try:
                from segment_anything import sam_model_registry
            except ImportError as e:
                raise ImportError("The 'segment_anything' module is not found in the environment. Please ensure it is installed.") from e
            
            # build model
            model = sam_model_registry[self.config.model_type](checkpoint=self.config.ckpt_path).to(self.device)
                
        return model
    
    def _build_generator(self):
        """
        Build the mask generator based on the configuration.
        """
        if self.config.model_select == "sam2":
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            generator = SAM2AutomaticMaskGenerator(
                model=self.model,
                points_per_side=self.config.points_per_side,
                points_per_batch=self.config.points_per_batch,
                min_mask_region_area=self.config.min_mask_region_area,
                mask_threshold=self.config.mask_segment_thresh,
                pred_iou_thresh=self.config.mask_pred_iou_thresh,
                box_nms_thresh=self.config.box_IoU_nms_thresh,
                crop_nms_thresh=self.config.crop_box_IoU_nms_thresh,
                stability_score_thresh=self.config.mask_stability_score_thresh,
                multimask_output=self.config.multimask_output,
                crop_n_layers=self.config.crop_n_layers,
                crop_n_points_downscale_factor=self.config.crop_n_points_downscale_factor,
                use_m2m=self.config.use_m2m
            )
        elif self.config.model_select == "sam1":
            from segment_anything import SamAutomaticMaskGenerator
            generator = SamAutomaticMaskGenerator(
                model=self.model,
                points_per_side=self.config.points_per_side,
                points_per_batch=self.config.points_per_batch,
                min_mask_region_area=self.config.min_mask_region_area,
                pred_iou_thresh=self.config.mask_pred_iou_thresh,
                stability_score_thresh=self.config.mask_stability_score_thresh,
                box_nms_thresh=self.config.box_IoU_nms_thresh,
                crop_nms_thresh=self.config.crop_box_IoU_nms_thresh,
                crop_n_layers=self.config.crop_n_layers,
                crop_n_points_downscale_factor=self.config.crop_n_points_downscale_factor
            )
            
        return generator
    
    def predict(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]]]:
        """
        Predict masks for the given image.
        
        Args:
            image (np.ndarray): The input image in HWC format.
        
        Returns:
            List[Dict[str, Any]]: A list of dictionaries containing mask information.
        """
        # generate masks
        self.generator.predictor.model.to(self.device)
        masks2,mask2_s,mask2_m,mask2_l = self.generator.generate(image)
        
        return masks2,mask2_s,mask2_m,mask2_l
    
class ImageProcessor:
    """
    A class to process images for mask prediction.
    """
    @staticmethod
    def load_image(image_path: str, min_edge: int = 2000) -> np.ndarray:
        """
        Load an image from a file path.
        """
        image = Image.open(image_path).convert("RGB")
        image = np.array(image)
        
        if min(image.shape[:2]) > min_edge:
            scale_factor = (min(image.shape[:2]) + min_edge - 1) // min_edge
            new_height = image.shape[0] // scale_factor
            new_width = image.shape[1] // scale_factor
            image = np.array(Image.fromarray(image).resize((new_width, new_height), Image.BILINEAR))
            print(f"Resized image to {new_width}x{new_height}")

        return image
    
