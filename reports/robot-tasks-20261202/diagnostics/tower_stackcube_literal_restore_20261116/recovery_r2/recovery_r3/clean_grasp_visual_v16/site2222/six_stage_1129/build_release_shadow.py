from pathlib import Path
import base64,json,zlib
h=Path(__file__).resolve().parent
before=(h/'literal_two_placements.py').read_text('utf8').splitlines()
s='\n'.join(before)+'\n'
def change(old,new):
    global s
    if s.count(old)!=1:raise ValueError(old)
    s=s.replace(old,new)
change('        self.releasing = torch.zeros_like(self.aligned)','''        self.releasing = torch.zeros_like(self.aligned)
        self.centered_path = torch.zeros_like(self.aligned)
        self.last_opening = torch.zeros_like(clock, dtype=torch.float)''')
change('self.over_goal, self.releasing, self.finished','self.over_goal, self.releasing, self.centered_path, self.finished')
change('        self.potential[ids] = self.paid[ids] = 0','        self.potential[ids] = self.paid[ids] = self.last_opening[ids] = 0')
change('        clear = release &', '''        # A centred open-hand drop takes several physics steps to settle.
        # Retain its history only while the block stays within the target column.
        column = (xy <= tolerance) & (z >= -.004) & (z <= .060)
        opening = (openness >= .65) | (openness > self.last_opening + .005)
        flight = self.centered_path & ~held & column & clean & (opening | self.releasing)
        release = release | flight
        over = over | flight
        clear = release &''')
change('        self.releasing = torch.where(fresh, release & ~handoff, self.releasing)','''        self.releasing = torch.where(fresh, release & ~handoff, self.releasing)
        self.centered_path = torch.where(fresh, ((carry & clean & above) | flight) & ~handoff, self.centered_path)
        self.last_opening = torch.where(fresh, openness, self.last_opening)''')
compile(s,'shadow_reward','exec')
(h/'centered_flight_candidate.py').write_text(s,'utf8')

