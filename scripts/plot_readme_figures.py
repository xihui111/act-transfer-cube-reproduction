"""Plot existing, accepted CSV records only. No model, simulator or timer is used."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
def workflow():
    candidates=[Path('/mnt/c/Windows/Fonts/msyh.ttc'),Path('C:/Windows/Fonts/msyh.ttc')]
    font_path=next((p for p in candidates if p.is_file()),None)
    if font_path is None:
        # Skip only the Chinese schematic if the optional font is unavailable.
        return False
    font=FontProperties(fname=str(font_path))
    fig,ax=plt.subplots(figsize=(12,6.7));fig.subplots_adjust(left=.015,right=.985,bottom=.015,top=.98)
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax.text(.04,.94,'ACT 双臂方块转移项目流程',fontproperties=font,fontsize=20,fontweight='bold',color='#17354C')
    positions=[(.18,.78),(.5,.78),(.82,.78),(.82,.51),(.5,.51),(.18,.51),(.18,.23),(.5,.23),(.82,.23)]
    labels=[('01 场景与专家','MuJoCo 双臂操作\n脚本专家生成示范'),('02 合格数据','50 条正式轨迹\n每条 400 步'),
        ('03 划分与归一化','40 训练 / 10 验证\n仅训练集拟合统计'),('04 云端训练','V100 · FP32 · batch8\n10000 次参数更新'),
        ('05 选择模型','按验证 loss 选择 best\n第 9900 步'),('06 固定协议','同一模型与统计\n100 个测试初态'),
        ('07 闭环结果','未训练 0 / chunk 97\n重预测加集成 100'),('08 配对与失败分析','恢复原 3 个失败状态\nMcNemar p=0.25'),
        ('09 推理与交付','独立前向微基准\n图表 · 视频 · 交接与归档')]
    for index,((x,y),(title,body)) in enumerate(zip(positions,labels)):
        fill='#EEF4F8' if index<6 else '#EEF5F1'
        ax.add_patch(FancyBboxPatch((x-.137,y-.092),.274,.184,boxstyle='round,pad=0.008,rounding_size=0.015',facecolor=fill,edgecolor='#B9CBD6',lw=1.1))
        ax.text(x,y+.044,title,fontproperties=font,fontsize=12.5,fontweight='bold',ha='center',va='center',color='#17354C')
        ax.text(x,y-.026,body,fontproperties=font,fontsize=11,ha='center',va='center',linespacing=1.55,color='#304B60')
    for (x1,y1),(x2,y2) in zip(positions,positions[1:]):
        if y1==y2:
            sign=1 if x2>x1 else -1;start=(x1+sign*.147,y1);end=(x2-sign*.147,y2)
        else:start=(x1,y1-.102);end=(x2,y2+.102)
        ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','color':'#52788E','lw':1.8})
    ax.text(.5,.062,'单任务与单训练 seed  ·  结果分母均为 100  ·  图示为已完成流程',fontproperties=font,fontsize=10.5,ha='center',color='#526675')
    fig.savefig(ROOT/'assets/project-workflow.png',dpi=160);plt.close(fig)
    return True
def rows(rel):
    with (ROOT/rel).open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    training=rows('evidence/training/loss.csv')
    validation=rows('evidence/training/validation.csv')
    samples=rows('evidence/benchmark_samples.csv')
    assert len(training)==10000 and len(validation)==101 and len(samples)==100
    steps=[int(r['step']) for r in training]
    loss=[float(r['loss']) for r in training]
    vs=[int(r['step']) for r in validation]
    vl=[float(r['validation_loss']) for r in validation]
    latency=[float(r['latency_ms']) for r in samples]
    assert all(math.isfinite(v) and v>0 for v in loss+vl+latency)
    best=min(range(len(vl)),key=vl.__getitem__)
    summary=json.loads((ROOT/'evidence/summary.json').read_text(encoding='utf-8'))
    benchmark=summary['benchmark']['latency_ms']
    assert vs[best]==9900 and abs(vl[best]-.08254009187221527)<1e-10
    assert abs(statistics.median(latency)-benchmark['median_ms'])<1e-8
    ordered=sorted(latency);index=(len(ordered)-1)*.95;lower=math.floor(index)
    p95=ordered[lower]+(ordered[lower+1]-ordered[lower])*(index-lower)
    assert abs(p95-benchmark['p95_ms'])<1e-8
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    axes[0].plot(steps,loss,color='#91ADC6',lw=.6,alpha=.4,label='All 10,000 recorded updates')
    block_steps=[statistics.mean(steps[i:i+100]) for i in range(0,len(steps),100)]
    block_loss=[statistics.mean(loss[i:i+100]) for i in range(0,len(loss),100)]
    axes[0].plot(block_steps,block_loss,color='#126B9A',lw=1.8,label='Non-overlapping 100-update mean')
    axes[0].set(title='Training loss',xlabel='Parameter update',ylabel='L1 + 10 x KL (log scale)',yscale='log')
    axes[0].legend(fontsize=8,loc='upper right')
    axes[1].plot(vs,vl,color='#126B9A',marker='.',ms=3,lw=1.3,label='All 101 validation records')
    axes[1].scatter([vs[best]],[vl[best]],color='#DF6A19',s=48,zorder=4)
    axes[1].annotate(f'Best: update {vs[best]:,}\nloss = {vl[best]:.5f}',(vs[best],vl[best]),
                     xytext=(-145,44),textcoords='offset points',arrowprops={'arrowstyle':'->','color':'#DF6A19'})
    axes[1].set(title='Validation loss',xlabel='Parameter update',ylabel='Recorded validation loss (log scale)',yscale='log')
    axes[1].legend(fontsize=8,loc='upper right')
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_xlim(0,10000)
    fig.suptitle('Existing EXP-001 records | one training seed | loss is not task success',fontsize=12)
    fig.savefig(ROOT/'assets/training-curve.png',dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10.5,4.5),layout='constrained')
    bins=list(range(15,32))
    ax.hist(latency,bins=bins,color='#75A5C4',edgecolor='white')
    for value,color,style,label in [
        (20,'#777777',':','20 ms reference interval'),
        (benchmark['median_ms'],'#126B9A','--',f"Median {benchmark['median_ms']:.3f} ms"),
        (p95,'#DF6A19','--',f'P95 {p95:.3f} ms')]:
        ax.axvline(value,color=color,ls=style,lw=1.6,label=label)
    ax.set(xlabel='Single ACTPolicy forward latency (ms)',ylabel='Measured samples',xlim=(15,31))
    ax.set_title('RTX 3060 Laptop 6 GB | FP32 | batch 1 | 20 warm-up + 100 measured calls',fontsize=11)
    ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
    fig.text(.5,-.025,'Existing forward-only samples; excludes transfers, CPU aggregation, simulation and rendering.',ha='center',fontsize=9)
    fig.savefig(ROOT/'assets/forward-latency.png',dpi=160,bbox_inches='tight');plt.close(fig)
    workflow_drawn=workflow()
    inputs=['evidence/training/loss.csv','evidence/training/validation.csv','evidence/benchmark_samples.csv','evidence/summary.json']
    output={'status':'PLOTTED_FROM_EXISTING_ACCEPTED_RECORDS','inputs':{p:sha(ROOT/p) for p in inputs},
        'figures':{
            'assets/training-curve.png':{'purpose':'Show recorded training and validation convergence; both panels use logarithmic y axes.',
               'training_points':10000,'training_mean_block':100,'validation_points':101,'best_update':9900,'best_validation_loss':vl[best]},
            'assets/forward-latency.png':{'purpose':'Show existing forward-only latency distribution, not end-to-end control time.',
               'measured_samples':100,'median_ms':statistics.median(latency),'p95_ms':p95,'p95_method':'linear interpolation at (n-1)*0.95'}},
        'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False}
    if workflow_drawn:
        output['figures']['assets/project-workflow.png']={'purpose':'Static overview of the accepted project pipeline; same information as the editable README Mermaid source.',
            'source':'evidence/summary.json and README workflow, manually mapped to 9 stages',
            'font':'Microsoft YaHei local font; optional for this schematic only','new_experiments':False}
    (ROOT/'evidence/readme-figures-provenance.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':output['status'],'figures':list(output['figures']),'new_experiments':False}))
if __name__=='__main__':main()
