from pathlib import Path
w=Path(__file__).parent/'pad_alignment_1201';p=w/'literal_two_placements.py'
s=p.read_text()
s=s.replace('self.seated_release = torch.zeros_like(self.aligned)','self.seated_release = torch.zeros_like(self.aligned)\n        self.lifted_approach = torch.zeros_like(self.aligned)\n        self.opened_for_release = torch.zeros_like(self.aligned)')
s=s.replace('self.seated_release, self.finished','self.seated_release, self.lifted_approach, self.opened_for_release, self.finished')
s=s.replace('        over = clean &', '''        opening = (openness >= .65) | (openness > self.last_opening + .005)
        # At 20 Hz the final centering, lowering, and loss of bilateral grip
        # may occur between adjacent samples. Keep the elevated carry history
        # only through a clean approach. A shove after dropping cannot arm it.
        lifted = clean & carry & (self.lifted_approach | (z >= .008))
        arrived = clean & self.lifted_approach & release_window & (
            carry | (self.carrying & ~held & opening))
        over = arrived | clean &''')
s=s.replace('        opening = (openness >= .65) | (openness > self.last_opening + .005)\n        flight', '        flight')
s=s.replace('(carry | self.carrying | self.releasing)','(carry | self.carrying | self.releasing)')
s=s.replace('        clear = (self.seated_release | (release & (openness >= .65)))', '''        opened = release & (opening | self.opened_for_release)
        clear = (self.seated_release | opened)''')
s=s.replace('        self.seated_release = torch.where(fresh,','        self.lifted_approach = torch.where(fresh, lifted & ~handoff, self.lifted_approach)\n        self.opened_for_release = torch.where(fresh, opened & ~handoff, self.opened_for_release)\n        self.seated_release = torch.where(fresh,')
p.write_text(s,'utf8')

