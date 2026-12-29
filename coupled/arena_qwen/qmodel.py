"""Local text-only CPU or CUDA scoring. Optional audio, video and fused kernels
are disabled only in this process, leaving shared installations unchanged."""
import os,sys,time,json,math
from pathlib import Path
for ext in ('torchvision','torchaudio','librosa','flash_attn','flash_attn_3','fla','causal_conv1d','mamba_ssm','flash_linear_attention'):
    sys.modules[ext]=None
import torch
import transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
class Local:
    def __init__(self):
        torch.set_num_interop_threads(1)
        self.tok=AutoTokenizer.from_pretrained(os.environ['QWEN_MODEL'],local_files_only=True)
        self.tok.padding_side='left'
        self.model=AutoModelForCausalLM.from_pretrained(os.environ['QWEN_MODEL'],dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').eval().to(os.getenv("QWEN_DEVICE","cpu"))
        print(torch.__version__,transformers.__version__,type(self.model),torch.get_num_threads(),file=sys.stderr)
        self.ids=[self.tok.encode(x,add_special_tokens=False) for x in ['A','B']]
        assert all(len(z)==1 for z in self.ids)
    @torch.inference_mode()
    def score(self,text):
        messages=[self.tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True,enable_thinking=False) for s in text]
        x=self.tok(messages,add_special_tokens=False,return_tensors='pt',padding=True)
        x=x.to(self.model.device);st=time.perf_counter()
        y=self.model(**x,logits_to_keep=1,use_cache=False).logits[:,-1].float()
        val=y[:,[i[0] for i in self.ids]]
        prob=val.softmax(1)[:,0]
        assert torch.isfinite(prob).all()
        return prob.tolist(),x.input_ids.shape[-1],time.perf_counter()-st
if __name__=='__main__':
    m=Local()
    for n in [1,1,4,8]:
        print(m.score([('一个商家能在明天交货。约定今天交货，是否会迟交？A 是 B 否。只回答一个字母。' if i%2==0 else '这个商家今天就可以交货。约定后天交货，是否会迟交？A 是 B 否。只回答一个字母。') for i in range(n)]))
