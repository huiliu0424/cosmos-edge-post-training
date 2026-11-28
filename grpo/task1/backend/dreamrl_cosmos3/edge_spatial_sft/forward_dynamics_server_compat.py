_CONCAT_VIEWPOINT = 'This video contains concatenated views from multiple camera perspectives.'
_CONCAT_LAYOUT = 'The left half shows the third-person view; the right half shows the wrist-mounted camera.'

def _forward_dynamics_prompt(prompt: str) -> str:
    caption = prompt.rstrip()
    separator = ' ' if caption.endswith('.') else '. '
    return f'{caption}{separator}{_CONCAT_VIEWPOINT} {_CONCAT_LAYOUT}'
