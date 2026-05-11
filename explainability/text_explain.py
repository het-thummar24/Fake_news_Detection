def highlight_terms(text, suspicious_terms):
    highlighted = text
    for term in suspicious_terms:
        highlighted = highlighted.replace(term, f"<mark>{term}</mark>")
        highlighted = highlighted.replace(term.title(), f"<mark>{term.title()}</mark>")
    return highlighted
