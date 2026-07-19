import numpy as np

MAX_SEQ_LENGTH = 45  
GUIDE_LENGTH = 25  
CONTEXT_NT = 10  
ONEHOT_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3, '-': 4}
ZERO_HOT = [0, 0, 0, 0, 0]

FASTA_CODES = {'A': set(('A')), 'T': set(('T')), 'C': set(('C')), 'G': set(('G')),
               'U': set(('T')),
               'K': set(('G', 'T')), 'M': set(('A', 'C')), 'R': set(('A', 'G')), 
               'Y': set(('C', 'T')), 'S': set(('C', 'G')), 'W': set(('A', 'T')),
               'B': set(('C', 'G', 'T')), 'V': set(('A', 'C', 'G')), 
               'H': set(('A', 'C', 'T')), 'D': set(('A', 'G', 'T')), 
               'N': set(('A', 'T', 'C', 'G'))}

def onehot(b):
    if b == 'U': b = 'T'
    real_bases = FASTA_CODES.get(b, set(['-']))
    v = ZERO_HOT.copy()
    for b_real in real_bases:
        if b_real in ONEHOT_IDX:
            v[ONEHOT_IDX[b_real]] = 1.0 / len(real_bases)
    return v

def preprocess_rna(rna_seq):
    if not isinstance(rna_seq, str): return ""
    return rna_seq.upper().replace('U', 'T')

def prepare_model_input_for_batch(dna_seq, rna_seq, context_nt):
    guide_length = len(rna_seq)
    input_vec = []

    for pos in range(context_nt):
        if pos < len(dna_seq): v_target = onehot(dna_seq[pos])
        else: v_target = onehot('-')
        v_guide = ZERO_HOT.copy()
        input_vec.append(v_target + v_guide)

    for pos in range(guide_length):
        target_pos = context_nt + pos
        if target_pos < len(dna_seq): v_target = onehot(dna_seq[target_pos])
        else: v_target = onehot('-')
        if pos < len(rna_seq): v_guide = onehot(rna_seq[pos])
        else: v_guide = ZERO_HOT.copy()
        input_vec.append(v_target + v_guide)

    for pos in range(context_nt):
        target_pos = context_nt + guide_length + pos
        if target_pos < len(dna_seq): v_target = onehot(dna_seq[target_pos])
        else: v_target = onehot('-')
        v_guide = ZERO_HOT.copy()
        input_vec.append(v_target + v_guide)
    
    return np.array(input_vec, dtype='float32')

def prepare_dataset(df, is_training=False):
    print("Preparing dataset (using original logic)...")

    required_columns = ['guide_seq', 'target_at_guide']
    for col in required_columns:
        if col not in df.columns:
            if col == 'guide_seq' and 'crRNA' in df.columns: df['guide_seq'] = df['crRNA']
            elif col == 'target_at_guide' and 'DNA' in df.columns: df['target_at_guide'] = df['DNA']
    
    guide_seqs = df['guide_seq'].values
    target_seqs = df['target_at_guide'].values
    
    labels = None
    if is_training:
        if '30 min' in df.columns: labels = df['30 min'].values
        elif 'out_logk_measurement' in df.columns: labels = df['out_logk_measurement'].values
    else:
        if 'true value' in df.columns: labels = df['true value'].values

    X_combined = []
    valid_indices = []
    
    for i, (target, guide) in enumerate(zip(target_seqs, guide_seqs)):
        if not isinstance(target, str): target = str(target)
        if not isinstance(guide, str): guide = str(guide)
        
        guide = preprocess_rna(guide)
        if len(guide) > GUIDE_LENGTH: guide = guide[:GUIDE_LENGTH]
        elif len(guide) < GUIDE_LENGTH: guide = guide + '-' * (GUIDE_LENGTH - len(guide))
        
        if len(target) != MAX_SEQ_LENGTH:
            if len(target) > MAX_SEQ_LENGTH: target = target[:MAX_SEQ_LENGTH]
            else: target = target + '-' * (MAX_SEQ_LENGTH - len(target))
        
        try:
            model_input = prepare_model_input_for_batch(target, guide, CONTEXT_NT)
            model_input = model_input.reshape(model_input.shape[0], model_input.shape[1], 1)
            X_combined.append(model_input)
            valid_indices.append(i)
        except Exception as e:
            print(f"Warning: sample at row index {df.index[i]} could not be preprocessed and was skipped: {e}")
            continue
    
    X_combined = np.array(X_combined)
    if labels is not None:
        labels = labels[valid_indices]
    
    if np.isnan(X_combined).any(): X_combined = np.nan_to_num(X_combined)
    
    return X_combined, labels
