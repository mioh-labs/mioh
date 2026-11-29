"""Prepare a saved DiT layer for neutral MXFP8 memory/numeric testing.

No media, full DiT, app pack or training weights are changed. LoRA and small
projections remain separate. Dense control uses the same Metal/MLX bridge.
"""
import argparse
import json
import hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from probe_coreai_mx_metal import SOURCE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--reference',type=Path)
    source.add_argument('--checkpoint',type=Path)
    p.add_argument('--lora',type=Path)
    p.add_argument('--layer',type=int,default=0)
    p.add_argument('--omit-dense',action='store_true',help='MX-only payloads for a larger residency pilot')
    p.add_argument('--no-lora',action='store_true',
                   help='the checkpoint already holds the final weights (a baked or retrained model): no adapter at all')
    p.add_argument('--bake-lora',action='store_true',
                   help='add the LoRA into the base weights (W + B @ A, in float32, then bf16) before the MXFP8 '
                        'quantisation, instead of keeping it as a separate adapter; the layer then has no lora_down/up')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    if a.reference:
        weights=load_file(str(a.reference/'weights.safetensors'))
        provenance={'saved_layer':str(a.reference.resolve())}
    else:
        if a.lora is None and not a.no_lora:raise ValueError('--lora (or --no-lora) required with --checkpoint')
        from export_ltx23_dit_block_coreai import load_weights,load_lora_pairs
        if a.no_lora:
            weights=load_weights(a.checkpoint,a.layer,None,1.0)
        elif a.bake_lora:
            weights=load_weights(a.checkpoint,a.layer,a.lora,1.0)
        else:
            weights=load_weights(a.checkpoint,a.layer,None,1.0)
            weights.update(load_lora_pairs(a.lora,a.layer,1.0))
        weights={k:v.bfloat16() for k,v in weights.items()}
        if a.no_lora:
            provenance={'checkpoint':str(a.checkpoint.resolve()),'layer':a.layer,'lora_baked':True,'no_adapter':True}
        else:
            with a.lora.open('rb') as stream: lora_sha=hashlib.file_digest(stream,'sha256').hexdigest()
            provenance={'checkpoint':str(a.checkpoint.resolve()),'layer':a.layer,
                        'lora':str(a.lora.resolve()),'lora_sha256':lora_sha}
            if a.bake_lora: provenance['lora_baked']=True
    rest=dict(weights);catalog=[]
    for key,weight in weights.items():
        name=key.removesuffix('.weight')
        if not key.endswith('.weight') or weight.ndim!=2 or weight.shape[0]<64 or name+'.bias' not in weights:
            continue
        n,k=weight.shape
        if k%128: raise ValueError('K must be divisible by 128')
        folder=a.output/f'linear{len(catalog):02d}';folder.mkdir()
        weight=weight.bfloat16()
        grouped=weight.float().reshape(n,-1,32)
        exponents=torch.ceil(torch.log2((grouped.abs().amax(-1)/448).clamp(min=2**-126))).clamp(-126,127)
        q=(grouped/torch.exp2(exponents[...,None])).to(torch.float8_e4m3fn).view(torch.uint8).flatten(-2)
        scales=(exponents+127).to(torch.uint8)
        dense=weight.half()
        if not torch.isfinite(dense).all(): raise ValueError('Dense control fp16 overflow')
        q.numpy().tofile(folder/'q.bin');scales.numpy().tofile(folder/'scales.bin')
        if not a.omit_dense: dense.view(torch.uint16).numpy().tofile(folder/'dense.bin')
        weights[name+'.bias'].bfloat16().view(torch.uint16).numpy().tofile(folder/'bias.bin')
        catalog.append(dict(name=name,path=folder.name,n=n,k=k,
                            mxfp8_bytes=q.nbytes+scales.nbytes,dense_bytes=dense.nbytes))
        del rest[key],rest[name+'.bias']
        print('prepared',name,flush=True)
    save_file(rest,str(a.output/'rest.safetensors'))
    (a.output/'catalog.json').write_text(json.dumps(dict(linears=catalog,provenance=provenance,
        dense_payloads=not a.omit_dense,
        remaining_bytes=sum(t.nbytes for t in rest.values()),
        note=('MXFP8 weights with the LoRA baked in before quantisation; norms, gates and modulation retained'
              if (a.bake_lora or a.no_lora) else
              'MXFP8 base weights only; original separate LoRA, norms, gates and modulation retained')),indent=2))
    wrapper=r'''
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void mx_linear(device half* xp [[buffer(0)]],device uchar* qp [[buffer(1)]],
 device uchar* sp [[buffer(2)]],device bfloat* bp [[buffer(3)]],device bfloat* yp [[buffer(4)]],
 constant uint4& dims [[buffer(5)]],uint3 group_id [[threadgroup_position_in_grid]],uint local_id [[thread_index_in_threadgroup]]) {
 tensor<device half,dextents<int,2>,tensor_inline> x(xp,dextents<int,2>(dims.z,dims.x),array<int,2>{1,int(dims.z)});
 tensor<device uchar,dextents<int,2>,tensor_inline> q(qp,dextents<int,2>(dims.z,dims.y),array<int,2>{1,int(dims.z)});
 tensor<device uchar,dextents<int,2>,tensor_inline> scales(sp,dextents<int,2>(dims.z/32,dims.y),array<int,2>{1,int(dims.z/32)});
 tensor<device bfloat,dextents<int,1>,tensor_inline> bias(bp,dextents<int,1>(dims.y),array<int,1>{1});
 tensor<device bfloat,dextents<int,2>,tensor_inline> out(yp,dextents<int,2>(dims.y,dims.x),array<int,2>{1,int(dims.y)});
'''
    dense_kernel=r'''
kernel void dense_linear(device half* xp [[buffer(0)]],device half* wp [[buffer(1)]],
 device uchar* unused [[buffer(2)]],device bfloat* bp [[buffer(3)]],device bfloat* yp [[buffer(4)]],
 constant uint4& dims [[buffer(5)]],uint3 gid [[threadgroup_position_in_grid]]) {
 tensor<device half,dextents<int,2>,tensor_inline> X(xp,dextents<int,2>(dims.z,dims.x),array<int,2>{1,int(dims.z)});
 tensor<device half,dextents<int,2>,tensor_inline> W(wp,dextents<int,2>(dims.z,dims.y),array<int,2>{1,int(dims.z)});
 auto A=X.slice(0,gid.y*32);auto B=W.slice(0,gid.x*32);
 constexpr auto desc=matmul2d_descriptor(32,32,dynamic_length_v<int>,false,true,false);
 matmul2d<desc,execution_simdgroups<4>> op;
 auto acc=op.get_destination_cooperative_tensor<decltype(A),decltype(B),float>();op.run(A,B,acc);
 for(uint i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) {
  auto ij=acc.get_multidimensional_index(i);uint n=gid.x*32+ij[0],m=gid.y*32+ij[1];
  if(n<dims.y && m<dims.x) yp[m*dims.y+n]=bfloat(acc[i]+float(bp[n]));
 }
}
'''
    defines='#define BK 128\n#define PACK 1\n#define MX_FORMAT metal_fp8_e4m3_format\n'
    (a.output/'kernels.metal').write_text(defines+wrapper+SOURCE+'\n}\n'+dense_kernel)


if __name__=='__main__':main()
