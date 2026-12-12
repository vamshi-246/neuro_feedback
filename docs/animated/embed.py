import re,base64,sys
src,out=sys.argv[1:3]
s=open(src).read()
def f(m):
    return 'src="data:image/png;base64,'+base64.b64encode(open('fig/'+m.group(1),'rb').read()).decode()+'"'
open(out,'w').write(re.sub(r'src="fig/([^"]+)"',f,s))
