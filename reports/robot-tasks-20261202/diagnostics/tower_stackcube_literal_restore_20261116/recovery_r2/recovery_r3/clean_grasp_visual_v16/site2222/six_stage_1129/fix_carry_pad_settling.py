from pathlib import Path
h=Path(__file__).resolve().parent
p=h/'carry_pad_target_1201/literal_two_placements.py';s=p.read_text('utf8')
old='''        flight = self.centered_path & ~held & column & clean & (opening | self.releasing)
        release = release | flight
        over = over | flight'''
new='''        # Landing can briefly accelerate the red block while it stays seated
        # on blue. Keep an authorized drop through that impact, but require
        # stable support before granting release credit or counting success.
        intact_support = ~upper | (info['ab_current'] & (red_blue > .05))
        landing = ((self.centered_path | self.releasing | self.seated_release)
                   & ~held & column & intact_support & ~collision & ~table
                   & (opening | self.opened_for_release | self.seated_release))
        flight = landing & clean
        release = release | flight
        over = over | flight'''
assert old in s;s=s.replace(old,new)
s=s.replace('phase = 1 + upper.long() * 3 + (armed | carry | release).long() + (carry | release).long()','release_phase = release | landing\n        phase = 1 + upper.long() * 3 + (armed | carry | release_phase).long() + (carry | release_phase).long()')
s=s.replace('        potential = torch.where(handoff, 5., potential)','        potential = torch.where(landing & ~clean, self.potential, potential)\n        potential = torch.where(handoff, 5., potential)')
s=s.replace('fresh, opened & ~handoff, self.opened_for_release','fresh, (opened | landing) & ~handoff, self.opened_for_release')
s=s.replace('((carry & clean & above) | flight)','((carry & clean & (above | release)) | landing)')
p.write_text(s,'utf8')

