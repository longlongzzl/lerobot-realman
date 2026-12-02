from inspect_carry_train_pack import unpack
import ast,sys
wrapper=unpack('eval22_2441_fixed')
native=next(n.value.value for n in ast.parse(wrapper).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='native')
if __name__=='__main__':
    if sys.argv[1]=='w':
        print('\n'.join(x for x in wrapper.splitlines() if not x.startswith('native=')))
    else:
        lines=native.splitlines()
        for i,x in enumerate(lines):
            if int(sys.argv[2])<=i+1<=int(sys.argv[3]):print(i+1,x)

