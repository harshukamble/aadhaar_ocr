\
#!/usr/bin/env python3
import re
from dateutil import parser
from unidecode import unidecode

MOBILE_RE = re.compile(r'^[6-9]\d{9}$')

def normalize_aadhaar(raw):
    if not raw: return None
    s = re.sub(r'\D', '', raw)
    if len(s) == 12:
        return s
    return None

def format_aadhaar(s):
    if not s: return None
    return ' '.join([s[i:i+4] for i in range(0,12,4)])

def normalize_mobile(raw):
    if not raw: return None
    s = re.sub(r'\D', '', raw)
    if s.startswith('91') and len(s) == 12:
        s = s[2:]
    if MOBILE_RE.match(s):
        return s
    return None

def parse_dob(raw):
    if not raw: return None
    txt = unidecode(raw.strip())
    patterns = [r'(\d{1,2})[\/\-.](\d{1,2})[\/\-.](\d{4})', r'(\d{4})[\/\-.](\d{1,2})[\/\-.](\d{1,2})']
    for p in patterns:
        m = re.search(p, txt)
        if m:
            try:
                dt = parser.parse(m.group(0), dayfirst=True)
                return dt.strftime("%Y-%m-%d")
            except:
                pass
    try:
        dt = parser.parse(txt, dayfirst=True, fuzzy=True)
        return dt.strftime("%Y-%m-%d")
    except:
        return None

def normalize_gender(raw):
    if not raw: return None
    r = raw.strip().lower()
    if r in ['m', 'male', 'पुरुष']:
        return 'MALE'
    if r in ['f', 'female', 'महिला']:
        return 'FEMALE'
    if 'trans' in r or 'third' in r:
        return 'TRANSGENDER'
    return None
