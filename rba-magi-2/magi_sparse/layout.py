"""Zero-based T,H,W in row-major video followed by audio,text,pad."""
V,A=93600,176

def protected(rank, rows, blocks):
    qblocks=(rows+255)//256
    result=[]
    for i in range(qblocks):
        start=rank*rows+i*256
        end=min(start+256,(rank+1)*rows)
        if end>V:
            result.append(list(range(blocks)))
            continue
        # Local spatial stripe with ±2 rows in all frames and a full current frame.
        keep=set(range(V//128,blocks))
        for t in range(start//3600,(end-1)//3600+1):
            keep.update(range(t*3600//128,((t+1)*3600+127)//128))
            lo=max(0,start-t*3600-160)
            hi=min(3600,end-t*3600+160)
            for j in range(26):
                keep.update(range((j*3600+lo)//128,(j*3600+hi+127)//128))
        result.append(sorted(keep))
    return result

