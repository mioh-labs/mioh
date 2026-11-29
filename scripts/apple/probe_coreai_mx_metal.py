"""Apple MXFP8/MXFP4 scale-plane TensorOps pilot, not a production model."""
import argparse
import json
from pathlib import Path
import coreai_torch as ca
import numpy as np
import torch
from safetensors.torch import load_file

SOURCE = r'''
const uint K = x.get_extent(0), M = x.get_extent(1), N = scales.get_extent(1);
const uint nb = group_id.x * 32, mb = group_id.y * 32;
alignas(128) threadgroup uchar data[32 * 128];
alignas(128) threadgroup uchar scaleData[32 * (BK / 32)];
using scale_plane = tensor_blockwise<tensor_plane_scales, threadgroup metal_fp8_ue8m0_format, 32, 1>;
tensor<threadgroup MX_FORMAT, extents<int, BK, 32>, tensor_inline, scale_plane> B(
    data, extents<int, BK, 32>(), array<int, 2>{1, BK}, scale_plane(scaleData));
auto A = x.slice(0, mb);
constexpr auto desc = matmul2d_descriptor(32, 32, BK, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;
auto acc = op.get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
for (uint i=0; i<acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i]=0;
for (uint kk=0; kk<K; kk+=BK) {
    for (uint i=local_id; i<32*128; i+=128) {
        uint n=nb+i/128;
        data[i] = n<N ? q[kk / PACK + i%128, n] : uchar(0);
    }
    for (uint i=local_id; i<32*(BK/32); i+=128) {
        uint n=nb+i/(BK/32);
        scaleData[i] = n<N ? scales[kk/32+i%(BK/32),n] : uchar(127);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a = x.slice(kk,mb);
    op.run(a,B,acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint i=0; i<acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
    auto ij=acc.get_multidimensional_index(i); uint n=nb+ij[0], m=mb+ij[1];
    if (n<N && m<M) out[n,m]=bfloat(acc[i]+float(bias[n]));
}
'''


def decode(q, scales, bits):
    if bits == 8:
        values = q.view(torch.float8_e4m3fn).float()
    else:
        codes = torch.stack((q & 15, q >> 4), -1).flatten(-2).long()
        table = torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
        values = table[codes]
    return (values.reshape(scales.shape[0],-1,32)
            * torch.exp2(scales.float()[...,None]-127)).flatten(-2)


def ref8(x: torch.Tensor, q: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(x.float(),decode(q,scales,8),bias.float()).bfloat16()


def ref4(x: torch.Tensor, q: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(x.float(),decode(q,scales,4),bias.float()).bfloat16()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bits',type=int,choices=(4,8),required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--m',type=int,default=64)
    p.add_argument('--metal-only',action='store_true',help='Metal 4.1 path; current Core AI custom kernels use Metal 4.0')
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(42)
    if args.reference:
        w=load_file(str(args.reference/'weights.safetensors'))
        weight=w['ff.net.0.proj.weight'].bfloat16();bias=w['ff.net.0.proj.bias'].bfloat16()
        x=load_file(str(args.reference/'ffn-inputs.safetensors'))['x'][:args.m].float()
    else:
        weight=(torch.randn(64,256)/16).bfloat16();bias=torch.randn(64).bfloat16()/100
        x=torch.randn(args.m,256)
    if weight.shape[1] % (128 if args.bits == 8 else 256):
        raise ValueError('K must be a multiple of the native MX tile width')
    if not torch.isfinite(x.bfloat16().half()).all():
        raise ValueError('FP16 activation representation would overflow')
    grouped=weight.float().reshape(weight.shape[0],-1,32)
    maximum=448 if args.bits==8 else 6
    exp=torch.ceil(torch.log2((grouped.abs().amax(-1)/maximum).clamp(min=2**-126))).clamp(-126,127)
    normalized=grouped/torch.exp2(exp[...,None])
    if args.bits==8:
        q=normalized.to(torch.float8_e4m3fn).view(torch.uint8).flatten(-2)
    else:
        boundaries=torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.])
        codes=(torch.bucketize(normalized.abs().contiguous(),boundaries)
               + (normalized<0).long()*8).to(torch.uint8).flatten(-2)
        q=codes[:,0::2] | (codes[:,1::2]<<4)
    scales=(exp+127).to(torch.uint8);reference=ref8 if args.bits==8 else ref4
    defines=('#define BK 128\n#define PACK 1\n#define MX_FORMAT metal_fp8_e4m3_format\n'
             if args.bits==8 else '#define BK 256\n#define PACK 2\n#define MX_FORMAT metal_fp4_e2m1_format\n')
    kernel=ca.TorchMetalKernel(name=f'roi_mxfp{args.bits}_linear',input_names=['x','q','scales','bias'],
        result_names=['out'],src=SOURCE,torch_defn=reference,
        helper_src=defines,
        metal_params=[ca.MetalParameter('group_id','uint3','threadgroup_position_in_grid'),
                      ca.MetalParameter('local_id','uint','thread_index_in_threadgroup')])
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('q',q);self.register_buffer('scales',scales);self.register_buffer('bias',bias)
        def forward(self,x):
            return kernel(x.bfloat16(),self.q,self.scales,self.bias,
                threads_per_grid=((weight.shape[0]+31)//32*128,(x.shape[0]+31)//32,1),
                threads_per_thread_group=(128,1,1),result_shapes=[[x.shape[0],weight.shape[0]]]).float()
    x.numpy().tofile(args.output/'x.f32');(args.output/'inputs.json').write_text(json.dumps({'x':list(x.shape)}))
    expected=reference(x.bfloat16(),q,scales,bias).float().numpy();np.save(args.output/'reference.npy',expected)
    original=torch.nn.functional.linear(x.bfloat16().float(),weight.float(),bias.float()).numpy()
    (args.output/'report.json').write_text(json.dumps({'bits':args.bits,'m':x.shape[0],'n':weight.shape[0],
        'k':weight.shape[1],'packed_weight_bytes':q.nbytes,'scale_bytes':scales.nbytes,
        'expanded_bf16_bytes':weight.nbytes,'relative_output_l2_vs_bf16':float(np.sqrt(np.sum((expected-original)**2)/np.sum(original**2)))},indent=2))
    for name,tensor in [('x',x.bfloat16().half().view(torch.uint16)),('q',q),('scales',scales),
                        ('bias',bias.view(torch.uint16))]:
        tensor.numpy().tofile(args.output/(name+'.bin'))
    wrapper=r'''
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void mx_linear(device half* xp [[buffer(0)]], device uchar* qp [[buffer(1)]],
    device uchar* sp [[buffer(2)]], device bfloat* bp [[buffer(3)]],
    device bfloat* yp [[buffer(4)]], constant uint4& dims [[buffer(5)]],
    uint3 group_id [[threadgroup_position_in_grid]], uint local_id [[thread_index_in_threadgroup]]) {
    tensor<device half,dextents<int,2>,tensor_inline> x(xp,dextents<int,2>(dims.z,dims.x),array<int,2>{1,int(dims.z)});
    tensor<device uchar,dextents<int,2>,tensor_inline> q(qp,dextents<int,2>(dims.z/PACK,dims.y),array<int,2>{1,int(dims.z/PACK)});
    tensor<device uchar,dextents<int,2>,tensor_inline> scales(sp,dextents<int,2>(dims.z/32,dims.y),array<int,2>{1,int(dims.z/32)});
    tensor<device bfloat,dextents<int,1>,tensor_inline> bias(bp,dextents<int,1>(dims.y),array<int,1>{1});
    tensor<device bfloat,dextents<int,2>,tensor_inline> out(yp,dextents<int,2>(dims.y,dims.x),array<int,2>{1,int(dims.y)});
'''
    (args.output/'kernel.metal').write_text(defines+wrapper+SOURCE+'\n}\n')
    if args.metal_only:
        print('prepared standalone Metal 4.1 inputs',flush=True)
        return
    ep=torch.export.export(Probe(),(x,)).run_decompositions(ca.get_decomp_table())
    c=ca.TorchConverter();c.register_custom_kernels([kernel]);c.add_exported_program(ep,input_names=['x'],output_names=['x_out'],entrypoint_name='main')
    program=c.to_coreai();program.optimize();program.save_asset(args.output/'mx.aimodel')
    print('exported MXFP',args.bits,flush=True)


if __name__=='__main__': main()
