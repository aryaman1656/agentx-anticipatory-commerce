"""Words that never carry a filter. The agent skips them without asking the translator, so the
model only ever runs on words that are genuinely new."""

FILLER = set("""
a an the i i'm i'd im id me my mine we us our you your yours it its it's this that these those
is am are was were be been being do does did have has had having can could would should will
shall may might must want wants wanted need needs needed like likes looking look find show get
give buy order bring send see searching search help please pls plz thanks thank thx kindly hey hi
hello yo ok okay sure yes yeah yep hmm um uh umm err well so then just also too very really
quite any some something anything one ones thing things stuff item items pair piece for to of
in on at by from with without about as into onto over than then there here what which who whom
whose where when why how if or and but not nothing all both each either neither more most less
least few many much own same other another such only own new nice good great best cool nothing
too flashy fancy simple plain office gym wedding party gift present dad mom mum father mother
brother sister son daughter wife husband friend kid kids week weekend today tomorrow tonight
day days month time it's that's there's what's let's let maybe perhaps actually-no
mujhe mere mera meri liye ke ki ka ko se hai hain ho tha thi kya kyaa aapke aapka aap tum
paas milega milegi milenge chahiye chaiye chahie dikhao dikha dikhana dikhaiye dena dedo de
na naa bhaiya bhai yaar ji haan han acha accha achha theek thik wala waala wali waali wale
kuch koi ek aur bhi bas sirf abhi
colour color coloured colored shade brand number special
""".split())
