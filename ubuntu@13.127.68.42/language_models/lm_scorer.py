import os

class KenLMScorer:
    """Wrapper for KenLM to provide score during Beam Search"""
    def __init__(self, model_path, alpha=0.1, beta=1.0):
        try:
            import kenlm
        except ImportError:
            raise ImportError("Please install kenlm: pip install https://github.com/kpu/kenlm/archive/master.zip")
            
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Language model {model_path} not found.")
            
        self.model = kenlm.Model(model_path)
        self.alpha = alpha # LM weight
        self.beta = beta   # Word insertion penalty
        
    def score(self, context, next_word):
        """
        context: List of strings (previous words/tokens)
        next_word: String
        Returns log probability of next_word given context.
        """
        # Join words with space for KenLM state
        sentence = " ".join(context + [next_word])
        
        # KenLM returns log10 probability. Convert if necessary or use as is.
        # We usually use log10 prob directly as score.
        score = self.model.score(sentence, bos=True, eos=False)
        
        # We want the conditional probability P(next_word | context)
        # P(A, B) = P(B|A)P(A) => P(B|A) = P(A, B) / P(A) -> log P(B|A) = log P(A, B) - log P(A)
        
        if len(context) > 0:
            context_str = " ".join(context)
            context_score = self.model.score(context_str, bos=True, eos=False)
            conditional_score = score - context_score
        else:
            conditional_score = score
            
        # Apply alpha weighting and beta word insertion penalty
        return self.alpha * conditional_score + self.beta
