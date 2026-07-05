import os

tdc_path = r'C:\Users\Pappu Bhatt\OneDrive\Desktop\dti-prediction\venv\Lib\site-packages\tdc'

fix = '''try:
    import pkg_resources
except ImportError:
    import importlib.metadata as _meta
    class pkg_resources:
        @staticmethod
        def get_distribution(name):
            class D:
                version = _meta.version(name)
            return D()'''

for root, dirs, files in os.walk(tdc_path):
    for f in files:
        if f.endswith('.py'):
            fp = os.path.join(root, f)
            content = open(fp).read()
            if 'get_distribution' in content:
                # Remove any previous broken patch attempts
                lines = content.split('\n')
                new_lines = []
                skip = False
                for line in lines:
                    if 'import importlib.metadata as pkg_resources' in line:
                        skip = False
                        continue
                    new_lines.append(line)
                content = '\n'.join(new_lines)
                # Now apply clean fix
                content = content.replace('import pkg_resources', fix)
                open(fp, 'w').write(content)
                print(f'patched: {f}')

print('done')