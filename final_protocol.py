"""Frozen design for the final report. No selection by the observed test metrics."""
from dataclasses import asdict, dataclass
from common import read

@dataclass(frozen=True)
class Arm:
    tag:str
    method:str
    mean:float
    rank:int=0
    mode:str="flat"

    def scales(self,n=30):
        if n < 2:
            raise ValueError("At least two denoising steps required")
        sign={"flat":0,"up":1,"down":-1}[self.mode]
        return [self.mean*(1+sign*(k/(n-1)-0.5)) for k in range(n)]

    def spec(self):
        return asdict(self)


ARMS={arm.tag:arm for arm in [
    Arm("control","control",0.),
    *(Arm(f"r{rank}_{code}", "lora", value, rank)
      for rank in (4,8,16) for code,value in (("04",.4),("08",.8),("12",1.2))),
    *(Arm(f"ip_{code}","ip",value) for code,value in (("03",.3),("06",.6),("09",.9))),
    *(Arm(f"r8_{mode}","lora",.8,8,mode) for mode in ("up","down")),
    *(Arm(f"ip_{mode}","ip",.6,0,mode) for mode in ("up","down"))
]}
PHOTOS=read("data/manifest.json")["photos"]
DEV=[p["image_id"] for p in PHOTOS if p["split"]=="dev"]
TEST=[p["image_id"] for p in PHOTOS if p["split"]=="test"]
# Central points fixed a priori. Dynamic test arms use the rising schedule (hypothesis H3).
MAIN=["ip_06","r8_08","control","r8_up","ip_up"]
SEED_CHECK=["ip_06","r8_08"]
SEED_IDS=TEST[1::4]  # every fourth photo starting with the second, preserving manifest order
EXTRA_SEEDS=[29,43]


def matrix(block):
    if block=="dev":
        return [(tag,i,17) for tag in ARMS for i in DEV]
    if block=="test":
        return [(tag,i,17) for tag in MAIN for i in TEST]
    if block=="seeds":
        return [(tag,i,s) for tag in SEED_CHECK for s in EXTRA_SEEDS for i in SEED_IDS]
    raise ValueError(block)
