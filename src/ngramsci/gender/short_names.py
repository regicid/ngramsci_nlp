"""First names of 2-3 letters -> share of men among births (INSEE national first-name file, 2025 edition, all years, > 99 births).

prenoms_clean.csv has no name shorter than 4 letters, so Léa, Eva, Luc or Guy gave no cue. Accents are removed and the
spellings added up (léa + lea). Left out: particles, common words, and names that are mostly surnames in the press
(van, ben, el, roy, duc, li, kim...).
"""

SHORT_NAMES = {
    'aby': 0.000, 'ada': 0.031, 'ael': 0.866, 'ali': 0.998, 'aly': 0.973, 'ame': 0.955, 'amr': 1.000, 'amy': 0.002,
    'ana': 0.000, 'ann': 0.000, 'ari': 0.987, 'ary': 0.986, 'ava': 0.000, 'avi': 1.000, 'awa': 0.000, 'aya': 0.000,
    'ayo': 0.296, 'bob': 1.000, 'dan': 0.995, 'dea': 0.000, 'dov': 1.000, 'dua': 0.000, 'eda': 0.000, 'edy': 0.988,
    'ela': 0.000, 'eli': 0.954, 'ely': 0.622, 'ema': 0.000, 'emi': 0.000, 'emy': 0.000, 'ena': 0.000, 'eva': 0.000,
    'eve': 0.000, 'evi': 0.038, 'evy': 0.007, 'ewa': 0.000, 'eya': 0.000, 'gad': 1.000, 'gia': 0.214, 'gil': 0.986,
    'guy': 0.999, 'ian': 1.000, 'ida': 0.004, 'ily': 0.027, 'isa': 0.658, 'iva': 0.000, 'ivo': 1.000, 'ivy': 0.028,
    'iza': 0.000, 'jad': 0.976, 'jan': 1.000, 'jao': 1.000, 'jay': 0.929, 'jed': 1.000, 'jef': 1.000, 'jil': 0.114,
    'jim': 0.981, 'joa': 0.615, 'joe': 0.906, 'jon': 1.000, 'joy': 0.046, 'jul': 1.000, 'jun': 0.775,
    'kai': 0.987, 'ken': 1.000, 'keo': 0.992, 'kym': 0.064, 'lea': 0.001, 'lee': 0.646, 'leo': 0.997, 'lev': 0.659,
    'lia': 0.000, 'lio': 0.382, 'liv': 0.000, 'liz': 0.000, 'loa': 0.025, 'loe': 0.507, 'lou': 0.073, 'lua': 0.016,
    'luc': 0.998, 'luz': 0.007, 'lya': 0.000, 'lyn': 0.000, 'lyo': 0.838, 'lys': 0.051, 'lyv': 0.000, 'lyz': 0.000,
    'mae': 0.657, 'max': 0.992, 'meg': 0.000, 'mei': 0.000, 'mel': 0.759, 'mia': 0.000, 'mio': 0.857, 'mya': 0.000,
    'nae': 0.487, 'nao': 0.856, 'nea': 0.000, 'nel': 0.838, 'nia': 0.000, 'noa': 0.831, 'noe': 0.998, 'nur': 0.015,
    'nya': 0.000, 'nyl': 1.000, 'oan': 1.000, 'ona': 0.000, 'ova': 0.000, 'pia': 0.000, 'pio': 1.000, 'pol': 1.000,
    'rim': 0.000, 'ron': 1.000, 'rui': 1.000, 'rym': 0.000, 'ryo': 1.000, 'ryu': 1.000, 'sam': 0.900, 'sia': 0.000,
    'sid': 1.000, 'soa': 0.388, 'sya': 0.000, 'tao': 0.985, 'ted': 1.000, 'teo': 1.000, 'tia': 0.000, 'tim': 1.000,
    'tom': 1.000, 'tya': 0.000, 'tym': 1.000, 'ugo': 1.000, 'uma': 0.000, 'xan': 1.000, 'yan': 0.999, 'yao': 1.000,
    'yse': 0.037, 'yva': 0.000, 'yve': 0.913, 'zac': 1.000, 'zak': 1.000, 'zao': 0.781, 'zea': 0.000, 'zia': 0.000,
    'zoa': 0.000, 'zoe': 0.005, 'zya': 0.000,
}
