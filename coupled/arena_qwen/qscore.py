"""Qwen3.5-2B text-only, constrained first-token categorical inference, bf16."""
import os, sys, time, json
from qmodel import torch,Local

class Graph(Local):
    def __init__(self,n=4,width=256):
        super().__init__()
        self.n=n
        device=self.model.device
        self.width=width
        self.tokens=torch.ones((n,width),device=device,dtype=torch.long)
        self.end=torch.full((n,),width-1,device=device,dtype=torch.long)
        self.rows=torch.arange(n,device=device)
        self.index=torch.tensor([z[0] for z in self.ids],device=device)
        self.graph=None
        if device.type=='cuda':
            with torch.inference_mode():
                s=torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3): self._step()
                torch.cuda.current_stream().wait_stream(s)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=s):
                    self.buf=self._step()
                self.graph=g
    def _step(self):
        # Causal model; only read final real token. Dummy suffix is never attended to.
        hidden=self.model.model(input_ids=self.tokens,use_cache=False).last_hidden_state
        logits=self.model.lm_head(hidden[self.rows,self.end]).float()
        pair=logits.index_select(-1,self.index)
        return torch.cat([pair,logits.logsumexp(-1,keepdim=True)],dim=1)
    @torch.inference_mode()
    def prob(self,text):
        assert 0<len(text)<=self.n
        messages=[self.tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True,enable_thinking=False) for s in text]
        # Right padding manually. Single capture shared across independent calls.
        tok=self.tok(messages,add_special_tokens=False).input_ids
        lengths=[len(t) for t in tok]
        if max(lengths)>self.width:raise ValueError(f'Prompt too long {max(lengths)}')
        cols=[t+[self.tok.pad_token_id]*(self.width-len(t)) for t in tok]
        while len(cols)<self.n:cols.append(cols[-1]);lengths.append(lengths[-1])
        self.tokens.copy_(torch.tensor(cols))
        self.end.copy_(torch.tensor(lengths)-1)
        if self.graph:
            self.graph.replay()
            out=self.buf[:len(text)].cpu()
        else:out=self._step()[:len(text)].cpu()
        assert torch.isfinite(out).all()
        return [dict(zA=a,zB=b,pA=1/(1+__import__('math').exp(b-a)),pair_mass=__import__('math').exp(a-z)+__import__('math').exp(b-z),n=l) for (a,b,z),l in zip(out.tolist(),lengths)]
if __name__=='__main__':
    m=Graph()
    texts=['What is 2+2? A) 4 B) 9. Respond with just the letter.','What is 2+2? A) 9 B) 4. Respond with just the letter.','Select the fruit. A. apple B. dog. Reply with only A or B.','Select the fruit. A. dog B. apple. Reply with only A or B.']
    print(m.prob(texts)); print('exact', [m.score([x])[0] for x in texts])
    t=time.monotonic()
    for _ in range(100):m.prob(texts)
    print('ms',10*(time.monotonic()-t))
