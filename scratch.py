import re
f=open('templates/index.html')
s=f.read()
f.close()
s=re.sub(r'(<div id="chart-[a-z-]+" style="height: (350|900)px;">)</div>', r'\1\n                        <div class="skeleton skeleton-chart"></div>\n                    </div>', s)
f=open('templates/index.html', 'w')
f.write(s)
f.close()
print('Done')
