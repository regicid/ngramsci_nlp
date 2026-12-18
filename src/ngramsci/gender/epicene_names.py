"""First names whose INSEE gender is contradicted by the pronouns of Le Monde (1944-2026).

Chains in the singular, the first name heads a mention without a title, il / elle majority: at least 8 chains and 30% with
the other gender (the dead zone already used on the INSEE ratio). Foreign usage (andrea, nicola, joan), another period
(camille, leonide), or a surname (patty, harris). They give no gender, for men and women alike.
"""

EPICENE_NAMES = frozenset("""
aby adria agata alaa alaia ally amal amber amra andrea arron artemis ashley aston augustine aveline aviva ayaan ayala
bambi cali camille candide cassandre chai charli christie cisse dado dalla dewi diarra dilan dima dior doria dudu edie
elia emi estrella fannie faye francia freda gaid genia ghali gia gill gillette ginger guilbert guillem haby haley
hamel hamida harris haya hedy hermes horia ilham ilhan isak izzy jackie jacqui jacquie janne jasmin jeanny jess jessy
joan josephe josy joyce juliet july kara katerine kelly kemi khadra kriss lalou leandre leni lennie leone leonide
leslie lillian lindsay lindsey loren lou lucrece luna luz mabrouk mackenzie madison maha mailly malaurie mallory mame
mana mane manea margerie mati medina mei meir melvine mercedes mery meta mimi nana nene nicky nicola nilda noa noor
nour nur olive orlan palma patty pearl pema perle philae raja riley rim rubis ruby saada saba sabah safa safi sandy
sega shadi shan shay simeone simha sinclair sissi soane solana sunny thai vania vartan vincente vivian vivien williams
yanick yona zara zia
""".split())
