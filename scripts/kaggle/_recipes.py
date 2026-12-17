"""Workflow presets shared by the launcher and the notebook export cell."""

from typing import NamedTuple


class Recipe(NamedTuple):
    method: str
    variant: str = ""
    tc_type: str = ""
    augmentation: str = ""
    epochs: int = 60
    batch_size: int = 64
    backbone: str = ""  # Nonempty only when the recipe requires a specific backbone.

    @property
    def output_family(self):
        if self.method in ("tstcc_swav", "tstcc_pcl"):
            return "tstcc", self.method.removeprefix("tstcc_")
        return self.method, self.variant or "base"


RECIPES = {
    "tstcc": Recipe("tstcc"),
    "swav": Recipe("swav", epochs=40),
    "crosshar": Recipe("crosshar"),
    "tstcc_tc_lstm": Recipe("tstcc", "tc_lstm", tc_type="lstm"),
    "tstcc_fft": Recipe("tstcc", "fft", augmentation="fft"),
    "tstcc_tcct": Recipe("tstcc", "tcct", tc_type="contrastive_transformer"),
    "tstcc_zou": Recipe("tstcc", "tcct_fft", tc_type="contrastive_transformer",
                       augmentation="fft", epochs=100, batch_size=128, backbone="tstcc_lstm"),
    "tstcc_swav": Recipe("tstcc_swav"),
    "tstcc_pcl": Recipe("tstcc_pcl"),
    "pcl": Recipe("pcl"),
}
