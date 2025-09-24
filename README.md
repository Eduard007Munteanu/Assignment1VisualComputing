

- Move the pictures into out/build/X64-Debug in order to have the code finding
them. 


- To run the pictures as 720x720, change imshow(...) to imshow720(...). This is
beneficial for CaptureIn4K pictures since they have 4K resolution and cannot 
be fully visualized on all screens. 

