"""Fixed paper mapping and score units. No numerical manuscript values are distributed here."""
PAPER={
'ewc_on':('Regu-EWC','EWC'),'si':('Regu-SI','SI'),'lwf':('Regu-LWF','LwF'),
'er_ml':('Repl-ER','ER'),'gss_ml':('Repl-GSS','GSS'),'gem_ml':('Repl-GEM','GEM'),
'gpm':('Repl-GPM','GPM'),'agem_ml':('Repl-AGEM','AGEM'),'der_ml':('Repl-DER','DER'),
'derpp_ml':('Repl-DER++','DER++'),'fdr_ml':('Repl-FDR','FDR'),'pnn':('ParIso-PNN','PNN'),
'dan':('ParIso-DAN','DAN'),'plop':('ClassCL-PLOP','PLOP'),'mib':('ClassCL-MiB','MiB'),
'sgd':('Non-CL','Non-CL')}
SHORT={k:v[1] for k,v in PAPER.items()}
SHORT.update({'lwf_repaired':'LwF (repaired)','joint':'Joint (partial labels)','rma':'Standalone reference',
              'agem_r':'AGEM-R (regular)','agem_r_ml':'AGEM-R (ml-)','hal':'HAL (regular)','hal_ml':'HAL (ml-)'})
for g in ('er','gss','gem','agem','der','derpp','fdr'):
    SHORT[g]=SHORT[g+'_ml']+' (regular)'
for k in ('mer','ewc_on','si','gpm','lwf','sgd'):
    SHORT[k+'_unnumbered']=SHORT.get(k,k.upper())+' (ml, unnumbered)'
EXTRAS={'cit':'CIT','clip_cis':'CLIP-CIS','conuseg':'ConUSEG','ewf':'EWF','ldka':'LDKA',
        'lgkd':'LGKD','nest':'NeST','pcdd':'PCDD','rebac':'ReBac'}
SHORT.update({'extra_'+k:v for k,v in EXTRAS.items()})
NATIVE={'C1':'MedSAM head','C2':'MedSAM + LoRA','C3':'MedSAM + LoRA + MiB',
        'sgd_disjoint':'Non-CL / disjoint','sgd_reuse':'Non-CL / reuse',
        'mib_disjoint':'MiB / disjoint','mib_reuse':'MiB / reuse'}
SHORT.update({'native_'+k:v for k,v in NATIVE.items()})
METRICS=('A-Dice','BWTR','RMA','WCD')
def track(k):
    if k in PAPER:return 'original'
    if k=='lwf_repaired':return 'repair'
    if k.startswith('extra_'):return 'supplement'
    if k.startswith('native_'):return 'native'
    if k.endswith('_unnumbered'):return 'unnumbered'
    if k=='rma':return 'reference'
    if k=='joint':return 'partial'
    return 'alternative'
