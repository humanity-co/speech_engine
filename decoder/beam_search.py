import math
import torch
import torch.nn.functional as F

class BeamSearchDecoder:
    """RNN-T Beam Search Decoder with optional Shallow Fusion."""
    def __init__(self, model, vocab, blank_id=0, beam_size=5, lm_scorer=None, lm_weight=0.1):
        self.model = model
        self.vocab = vocab # List of strings where index matches token ID
        self.blank_id = blank_id
        self.beam_size = beam_size
        self.lm_scorer = lm_scorer
        self.lm_weight = lm_weight
    
    def decode(self, encoder_out):
        """
        Decodes a single utterance from encoder_out.
        encoder_out: (time, encoder_dim)
        """
        device = encoder_out.device
        time_steps = encoder_out.size(0)
        
        # Initial state: (score, sequence, pred_hidden)
        # Sequence contains only <blank> at the start as context for predictor
        initial_hidden = self.model.predictor.init_hidden(1, device)
        initial_beam = [(0.0, [self.blank_id], initial_hidden)]
        
        for t in range(time_steps):
            enc_t = encoder_out[t].unsqueeze(0) # (1, encoder_dim)
            new_beam = []
            
            for score, seq, hidden in initial_beam:
                num_non_blank = 0
                max_expansions = 3 # prevent infinite non-blank loops
                
                # Active hypothesis loop at time t
                curr_score, curr_seq, curr_hidden = score, seq, hidden
                
                while num_non_blank <= max_expansions:
                    # Provide last non-blank token to predictor
                    last_token = torch.tensor([[curr_seq[-1]]], dtype=torch.long, device=device)
                    pred_out, next_hidden = self.model.predictor(last_token, curr_hidden)
                    
                    # Joint network
                    logits = self.model.joint(enc_t.unsqueeze(0), pred_out) # (1, 1, 1, vocab_size)
                    log_probs = F.log_softmax(logits.squeeze(), dim=-1)
                    
                    # Compute probabilities for topk (avoiding all vocab for speed)
                    top_log_probs, top_indices = log_probs.topk(self.beam_size)
                    
                    for p, idx in zip(top_log_probs, top_indices):
                        idx = idx.item()
                        p = p.item()
                        
                        # Calculate LM score if applicable
                        lm_score = 0.0
                        if self.lm_scorer is not None and idx != self.blank_id:
                            token_str = self.vocab[idx]
                            context = [self.vocab[i] for i in curr_seq if i != self.blank_id]
                            lm_score = self.lm_scorer.score(context, token_str) * self.lm_weight
                            
                        new_score = curr_score + p + lm_score
                        
                        if idx == self.blank_id:
                            # Time step advances, sequence does not grow, hidden state doesn't update
                            new_beam.append((new_score, curr_seq, curr_hidden))
                        else:
                            # Time step stays same, sequence grows, hidden state updates
                            new_seq = curr_seq + [idx]
                            new_beam.append((new_score, new_seq, next_hidden))
                            # Depending on exact RNN-T beam search variant, we might expand this immediately.
                            # For simplicity, we just add it to the beam to be processed in the next 't'.
                            # Production systems use ALSD (Alinea's Length Synchronous Decoding) or similar.
                    num_non_blank += max_expansions + 1 # Break expansion loop for this simple implementation
                    
            # Sort and prune beam
            new_beam.sort(key=lambda x: x[0], reverse=True)
            initial_beam = new_beam[:self.beam_size]
            
        # Return best hypothesis, stripping initial blank
        best_hyp = initial_beam[0][1][1:] 
        return best_hyp
